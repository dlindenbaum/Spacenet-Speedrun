"""Basemap for the cloud-native map: a PMTiles extract of the Protomaps planet build, plus the fonts and sprites its
MapLibre style needs, so the basemap is served from the same static dataset as everything else (no tile server).

The extract is cut straight out of the remote planet archive with HTTP range requests (only the directories and
tiles needed are read):
  * the whole world at zoom 0-6;
  * a wide area around each SpaceNet city at zoom 7-11;
  * each imagery strip / road-tile area (+ margin) at zoom 12-15 (MapLibre over-zooms beyond 15).

  python scripts/map/build_basemap.py <out_dir> --bounds <city_bounds.json> [--build 20261128]
"""
import argparse
import gzip
import json
import math
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from pmtiles.tile import Compression, deserialize_directory, deserialize_header, zxy_to_tileid
from pmtiles.writer import Writer

ASSETS = "https://cdn.jsdelivr.net/gh/protomaps/basemaps-assets@main"
UA = {"User-Agent": "spacenet-speedrun-map-builder/1.0"}
FONTS = ["Noto Sans Regular", "Noto Sans Medium", "Noto Sans Italic"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Remote:
    def __init__(self, url):
        self.url, self.n, self.bytes = url, 0, 0

    def get(self, off, length):
        for t in range(6):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={off}-{off + length - 1}", **UA})
                d = urllib.request.urlopen(req, timeout=120).read()
                assert len(d) == length, (len(d), length)
                self.n += 1
                self.bytes += length
                return d
            except Exception:
                if t == 5:
                    raise
                time.sleep(2 * (t + 1))


def lonlat_to_tile(lon, lat, z):
    n = 2 ** z
    x = int((lon + 180) / 360 * n)
    y = int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)
    return min(max(x, 0), n - 1), min(max(y, 0), n - 1)


def wanted_ids(bounds):
    ids = set()
    for z in range(0, 7):
        for x in range(2 ** z):
            for y in range(2 ** z):
                ids.add(zxy_to_tileid(z, x, y))
    for (x0, y0, x1, y1) in bounds.values():
        for z, margin in [(z, 0.6) for z in range(7, 12)] + [(z, 0.03) for z in range(12, 16)]:
            ax, ay = lonlat_to_tile(x0 - margin, y1 + margin, z)
            bx, by = lonlat_to_tile(x1 + margin, y0 - margin, z)
            for x in range(ax, bx + 1):
                for y in range(ay, by + 1):
                    ids.add(zxy_to_tileid(z, x, y))
    return sorted(ids)


def decomp(h, d):
    return gzip.decompress(d) if h["internal_compression"] == Compression.GZIP else d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--bounds", required=True)
    ap.add_argument("--build", default="20261128")
    a = ap.parse_args()
    out = Path(a.out) / "basemap"
    out.mkdir(parents=True, exist_ok=True)
    bounds = {k: v for k, v in json.loads(Path(a.bounds).read_text()).items() if not k.startswith("_")}
    src = Remote(f"https://build.protomaps.com/{a.build}.pmtiles")
    h = deserialize_header(src.get(0, 127))
    meta = json.loads(decomp(h, src.get(h["metadata_offset"], h["metadata_length"])))
    root = deserialize_directory(src.get(h["root_offset"], h["root_length"]))
    ids = wanted_ids(bounds)
    log("planet", h["max_zoom"], "max zoom;", len(ids), "tiles wanted")

    # resolve every wanted id to (offset, length) via the root and the leaf directories it needs
    leaves = {}

    def entries_for(entries, tid, depth=0):
        lo, hi = 0, len(entries) - 1
        while lo <= hi:  # last entry with tile_id <= tid
            m = (lo + hi) // 2
            if entries[m].tile_id <= tid:
                lo = m + 1
            else:
                hi = m - 1
        if hi < 0:
            return None
        e = entries[hi]
        if e.run_length == 0:  # leaf directory
            key = e.offset
            if key not in leaves:
                leaves[key] = deserialize_directory(src.get(h["leaf_directory_offset"] + e.offset, e.length))
            return entries_for(leaves[key], tid, depth + 1)
        if tid < e.tile_id + e.run_length:
            return e.offset, e.length
        return None

    found = [(t, entries_for(root, t)) for t in ids]
    found = [(t, r) for t, r in found if r]
    log(len(found), "tiles exist,", len(leaves), "leaf directories read")

    # fetch tile data, coalescing nearby ranges into ~4 MB reads
    spans = sorted({r for _, r in found})
    groups, cur = [], [spans[0]]
    for s in spans[1:]:
        if s[0] - (cur[-1][0] + cur[-1][1]) < 64 * 1024 and s[0] + s[1] - cur[0][0] < 4 * 2 ** 20:
            cur.append(s)
        else:
            groups.append(cur)
            cur = [s]
    groups.append(cur)
    data = {}

    def fetch(g):
        base = g[0][0]
        blob = src.get(h["tile_data_offset"] + base, g[-1][0] + g[-1][1] - base)
        return {s: blob[s[0] - base:s[0] - base + s[1]] for s in g}

    with ThreadPoolExecutor(16) as ex:
        for d in ex.map(fetch, groups):
            data.update(d)
    log(len(groups), "data reads,", f"{src.bytes / 1e6:.1f} MB read in {src.n} requests")

    with open(out / "basemap.pmtiles", "wb") as f:
        w = Writer(f)
        for t, r in found:
            w.write_tile(t, data[r])
        nh = {k: h[k] for k in ("tile_type", "tile_compression")}
        nh.update(min_zoom=0, max_zoom=15, min_lon_e7=-1800000000, min_lat_e7=-850000000, max_lon_e7=1800000000,
                  max_lat_e7=850000000, center_zoom=2, center_lon_e7=0, center_lat_e7=300000000)
        meta["description"] = (f"Extract of the Protomaps planet build {a.build}: world z0-6, SpaceNet city areas z7-15. "
                               "Data (c) OpenStreetMap contributors (ODbL).")
        w.finalize(nh, meta)
    log("basemap.pmtiles", f"{(out / 'basemap.pmtiles').stat().st_size / 1e6:.1f} MB")

    # fonts + sprites
    jobs = [(f"{ASSETS}/fonts/{urllib.parse.quote(fn)}/{r * 256}-{r * 256 + 255}.pbf",
             out / "fonts" / fn / f"{r * 256}-{r * 256 + 255}.pbf") for fn in FONTS for r in range(256)]
    jobs += [(f"{ASSETS}/sprites/v4/{n}{ext}", out / "sprites" / f"{n}{ext}") for n in ("light", "dark")
             for ext in (".json", ".png", "@2x.json", "@2x.png")]

    def dl(j):
        u, p = j
        if p.exists():
            return
        p.parent.mkdir(parents=True, exist_ok=True)
        for t in range(5):
            try:
                p.write_bytes(urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read())
                return
            except Exception:
                time.sleep(2 * (t + 1))
        raise RuntimeError(u)

    with ThreadPoolExecutor(16) as ex:
        list(ex.map(dl, jobs))
    log(len(jobs), "font / sprite files")


if __name__ == "__main__":
    main()
