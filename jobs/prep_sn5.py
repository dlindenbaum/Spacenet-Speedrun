# /// script
# dependencies = ["numpy", "pandas", "rasterio", "shapely>=2"]
# ///
"""HF Job (CPU): SpaceNet 5 road tiles (Moscow, Mumbai) in the format of jobs/prep_sn3.py, with a geographic split.

* Labelled cities: AOI_7_Moscow (1,353 tiles) and AOI_8_Mumbai (1,016). SN5's third test city, San Juan, is in
  test_public only and has no public labels, so it cannot be scored.
* Tiles: 1300 x 1300 PS-RGB, EPSG:4326 at 3.11e-6 (Moscow) / 2.81e-6 (Mumbai) degrees per pixel, i.e. 0.34 x 0.19 m
  and 0.31 x 0.29 m. They are kept at native resolution (the SN3 tiles are 0.30 x 0.24-0.29 m; the training scale
  jitter of 0.8-1.25 spans the difference).
* SN5 ships PS-RGB already as 8-bit. To match our other datasets it is re-stretched per city: 1st-99th percentile
  per channel (from 200 sampled tiles, non-zero pixels) -> 1..255, with 0 kept for no-data.
* Split: the tiles form one non-overlapping lattice per city. 1.2 km cells (3 x 3 tiles) are hashed: 20 % test,
  5 % tune, 75 % train. Whole cells keep test tiles from being surrounded by training tiles on all sides.
* Labels: WKT_Pix centre-lines from train_<AOI>_geojson_roads_speed_wkt_weighted_simp.csv (speed is not used).
Output (<out>): shards/<AOI>.npy + .json, road_labels.json, split.json, meta.json. Tile ids: AOI_7_Moscow_chip12.
"""
import argparse
import hashlib
import io
import json
import os
import re
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from shapely import wkt

BUCKET = "https://spacenet-dataset.s3.amazonaws.com"
AOIS = ["AOI_7_Moscow", "AOI_8_Mumbai"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, tries=6):
    for k in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=180).read()
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(2 * (k + 1))


def list_keys(prefix):
    out, tok = [], None
    while True:
        u = f"{BUCKET}/?list-type=2&prefix={prefix}" + ("&continuation-token=" + urllib.parse.quote(tok) if tok else "")
        t = fetch(u).decode()
        out += re.findall(r"<Key>(.*?)</Key>", t)
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", t)
        if not m:
            return [k for k in out if k.endswith(".tif")]
        tok = m.group(1)


def read(k):
    with rasterio.MemoryFile(fetch(f"{BUCKET}/{k}")) as m, m.open() as r:
        return r.read(), list(r.bounds), r.res[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/out/sn5")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    split = {"road_train": [], "road_tune": [], "road_test": []}
    labels, meta = {}, {"stretch": {}, "deg_per_px": {}, "n_tiles": {}}
    for a in AOIS:
        t0 = time.time()
        keys = sorted(list_keys(f"spacenet/SN5_roads/train/{a}/PS-RGB/"))
        tid = lambda k: f"{a}_" + re.search(r"_(chip\d+)\.tif", k).group(1)
        ids = [tid(k) for k in keys]
        df = pd.read_csv(io.BytesIO(fetch(f"{BUCKET}/spacenet/SN5_roads/train/{a}/"
                                          f"train_{a}_geojson_roads_speed_wkt_weighted_simp.csv")))
        for i, w in zip(df.ImageId, df.WKT_Pix):
            i = f"{a}_" + i.split("_")[-1]
            labels.setdefault(i, [])
            g = wkt.loads(w)
            if not g.is_empty:
                labels[i].append([[round(x, 2), round(y, 2)] for x, y in list(g.coords)])
        rng = np.random.default_rng(0)
        with ThreadPoolExecutor(args.workers) as ex:
            sample = list(ex.map(read, rng.choice(keys, size=200, replace=False)))
        px = np.concatenate([s[0].reshape(3, -1)[:, ::7] for s in sample], axis=1).astype(np.float32)
        px = px[:, px.sum(0) > 0]
        lo, hi = np.percentile(px, 1, axis=1), np.percentile(px, 99, axis=1)
        meta["stretch"][a] = [[float(l), float(h)] for l, h in zip(lo, hi)]
        local = Path("/tmp") / f"{a}.npy"
        arr = np.lib.format.open_memmap(local, mode="w+", dtype=np.uint8, shape=(len(ids), 1300, 1300, 3))
        bounds = [None] * len(ids)

        def proc(k):
            x, b, res = read(keys[k])
            assert x.shape == (3, 1300, 1300), (keys[k], x.shape)
            x = x.astype(np.float32)
            z = x.sum(0) == 0
            x = (np.clip((x - lo[:, None, None]) / (hi - lo)[:, None, None], 0, 1) * 254 + 1).astype(np.uint8)
            x[:, z] = 0
            arr[k] = x.transpose(1, 2, 0)
            bounds[k] = (b, res)
            if (k + 1) % 300 == 0:
                log(a, k + 1, "/", len(ids))

        with ThreadPoolExecutor(args.workers) as ex:
            list(ex.map(proc, range(len(ids))))
        arr.flush()
        res = bounds[0][1]
        meta["deg_per_px"][a] = res
        x0, y0 = min(b[0][0] for b in bounds), max(b[0][3] for b in bounds)
        for i, (b, _) in zip(ids, bounds):
            ix, iy = round((b[0] - x0) / (1300 * res)), round((y0 - b[3]) / (1300 * res))
            hh = int(hashlib.md5(f"{a}_{ix // 3}_{iy // 3}".encode()).hexdigest(), 16) % 100
            split["road_test" if hh < 20 else "road_tune" if hh < 25 else "road_train"].append(i)
        meta["n_tiles"][a] = len(ids)
        del arr
        os.system(f"cp {local} {out / 'shards' / f'{a}.npy'} && rm {local}")
        (out / "shards" / f"{a}.json").write_text(json.dumps(ids))
        log(a, len(ids), "tiles", {k: sum(i.startswith(a) for i in v) for k, v in split.items()},
            f"{time.time() - t0:.0f}s")
    all_ids = [i for v in split.values() for i in v]
    labels = {i: labels.get(i, []) for i in all_ids}
    meta["tiles_without_roads"] = sum(1 for v in labels.values() if not v)
    (out / "road_labels.json").write_text(json.dumps(labels))
    (out / "split.json").write_text(json.dumps({k: sorted(v) for k, v in split.items()}))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log("done", meta)


if __name__ == "__main__":
    main()
