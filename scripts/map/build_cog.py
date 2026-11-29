# /// script
# requires-python = ">=3.10"
# dependencies = ["rasterio>=1.4", "numpy"]
# ///
"""One cloud-optimized GeoTIFF per SpaceNet 2/3 city: the full WorldView-3 PS-RGB strip, in Web Mercator, as WebP.

The tile grid is GDAL's GoogleMapsCompatible tiling scheme with 512 px blocks, so every map tile at every zoom is
exactly one internal COG tile (full resolution = z19, 0.30 m; overviews z18, z17, ...). A browser needs only the
file header and one HTTP range request per tile -- no tile server.

Stretch: the same per-city 1-99 % percentile stretch the models see (stretch.json), with the story map's 0.9 gamma.
Pixels that are zero in every band (outside the strip) become transparent (alpha band, sparse tiles are not written).

  python scripts/map/build_cog.py AOI_2_Vegas <work_dir> <out.tif> --stretch stretch.json

Long strips (Paris is 70 km) are cut into chunks on the z12 Web Mercator tile grid instead (--chunk_zoom 12): one COG
per z12 tile, 32768 px square at z19 with every overview level grid-aligned. Only the source files a chunk needs are
downloaded and converted, and each is deleted once no later chunk needs it, so disk use stays bounded.

  python scripts/map/build_cog.py AOI_3_Paris <work_dir> <out_dir> --stretch stretch.json --chunk_zoom 12
"""
import math
import multiprocessing
import argparse
import json
import re
import shutil
import time
import urllib.request
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import rasterio
import rasterio.shutil as rshutil
from rasterio.enums import ColorInterp
from rasterio.windows import Window

S3 = "https://spacenet-dataset.s3.amazonaws.com"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def list_keys(prefix):
    keys, token = [], None
    while True:
        u = f"{S3}/?list-type=2&prefix={prefix}" + (f"&continuation-token={urllib.parse.quote(token)}" if token else "")
        x = urllib.request.urlopen(u, timeout=120).read().decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", x)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            return keys
        token = m.group(1)


def luts(lohi):
    v = np.arange(65536, dtype=np.float32)
    out = []
    for lo, hi in lohi:
        x = np.clip((v - lo) / (hi - lo), 0, 1)
        out.append((x ** 0.9 * 254 + 1).astype(np.uint8))
    return out


def to_rgba8(src, dst, lohi, decimate=1):
    """uint16 band-interleaved strip file -> 8-bit RGBA GTiff (ZSTD). Returns False if the file is all nodata.
    decimate > 1 averages d x d blocks (for a low-resolution overview of a whole strip)."""
    from rasterio.enums import Resampling

    lut = luts(lohi)
    any_data = False
    d = decimate
    with rasterio.open(src) as r:
        W, H = r.width // d, r.height // d
        prof = dict(driver="GTiff", width=W, height=H, count=4, dtype="uint8", crs=r.crs,
                    transform=r.transform * r.transform.scale(d, d), tiled=True, blockxsize=512, blockysize=512,
                    compress="ZSTD", zstd_level=1, predictor=2, interleave="pixel", photometric="RGB", alpha="YES")
        with rasterio.open(dst, "w", **prof) as w:
            w.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
            step = 1024 // d * d
            for y in range(0, H * d, step):
                h = min(step, H * d - y)
                a = r.read(window=Window(0, y, W * d, h), out_shape=(3, h // d, W),
                           resampling=Resampling.nearest if d == 1 else Resampling.average)
                y //= d
                valid = (a > 0).any(0)
                any_data |= bool(valid.any())
                o = np.empty((4, a.shape[1], W), np.uint8)
                for b in range(3):
                    o[b] = lut[b][a[b]]
                o[3] = np.where(valid, 255, 0)
                o[:3, ~valid] = 0
                w.write(o, window=Window(0, y, W, a.shape[1]))
    if not any_data:
        Path(dst).unlink()
    return any_data


def fetch(key, path):
    tmp = path.with_suffix(".part")
    for t in range(6):
        try:
            with urllib.request.urlopen(f"{S3}/{key}", timeout=300) as r, open(tmp, "wb") as f:
                while chunk := r.read(8 << 20):
                    f.write(chunk)
            tmp.rename(path)
            return path
        except Exception as e:
            log("retry", key, e)
            time.sleep(5 * (t + 1))
    raise RuntimeError(f"download failed: {key}")


def write_vrt(files, out):
    info = []
    for f in files:
        with rasterio.open(f) as r:
            info.append((f, r.transform, r.width, r.height))
    rx, ry = info[0][1].a, info[0][1].e
    ox, oy = min(t.c for _, t, *_ in info), max(t.f for _, t, *_ in info)
    W = max(round((t.c - ox) / rx) + w for _, t, w, _ in info)
    H = max(round((t.f - oy) / ry) + h for _, t, _, h in info)
    bands = []
    for b, ci in zip((1, 2, 3, 4), ("Red", "Green", "Blue", "Alpha")):
        srcs = "".join(
            f'<SimpleSource><SourceFilename relativeToVRT="0">{f}</SourceFilename><SourceBand>{b}</SourceBand>'
            f'<SrcRect xOff="0" yOff="0" xSize="{w}" ySize="{h}"/><DstRect xOff="{round((t.c - ox) / rx)}" '
            f'yOff="{round((t.f - oy) / ry)}" xSize="{w}" ySize="{h}"/></SimpleSource>' for f, t, w, h in info)
        bands.append(f'<VRTRasterBand dataType="Byte" band="{b}"><ColorInterp>{ci}</ColorInterp>{srcs}</VRTRasterBand>')
    Path(out).write_text(f'<VRTDataset rasterXSize="{W}" rasterYSize="{H}"><SRS>EPSG:4326</SRS>'
                         f'<GeoTransform>{ox}, {rx}, 0, {oy}, 0, {ry}</GeoTransform>{"".join(bands)}</VRTDataset>')
    log("vrt", len(info), "files", W, "x", H)


HALF = 20037508.342789244


def tile_bounds_m(x, y, z):
    t = 2 * HALF / 2 ** z
    return -HALF + x * t, HALF - (y + 1) * t, -HALF + (x + 1) * t, HALF - y * t


def lonlat_tile(lon, lat, z):
    n = 2 ** z
    return int((lon + 180) / 360 * n), int((1 - math.asinh(math.tan(math.radians(lat))) / math.pi) / 2 * n)


def src_bounds(key):
    for t in range(5):
        try:
            with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"), rasterio.open(f"/vsicurl/{S3}/{key}") as r:
                return tuple(r.bounds)
        except Exception:
            time.sleep(2 * (t + 1))
    raise RuntimeError(key)


def cog_copy(vrt, out, quality, extent=None):
    opts = dict(driver="COG", TILING_SCHEME="GoogleMapsCompatible", BLOCKSIZE=512, COMPRESS="WEBP", QUALITY=quality,
                RESAMPLING="BILINEAR", OVERVIEW_RESAMPLING="AVERAGE", ZOOM_LEVEL_STRATEGY="UPPER", SPARSE_OK="TRUE",
                BIGTIFF="YES", NUM_THREADS="ALL_CPUS", WARP_MEMORY_LIMIT=2048)
    if extent:
        opts.update(EXTENT=",".join(map(str, extent)), ALIGNED_LEVELS=7)
    with rasterio.Env(GDAL_CACHEMAX=4096, GDAL_NUM_THREADS="ALL_CPUS"):
        rshutil.copy(str(vrt), str(out), **opts)


def chunked(a, keys, lohi, work):
    """One COG per z{chunk_zoom} tile; sources fetched per chunk and released when no longer needed.

    The conversion pool uses 'spawn' and lives for the whole run: forking after GDAL has started its worker threads
    (the COG writer) can deadlock the children."""
    cpu = ProcessPoolExecutor(a.cpu, mp_context=multiprocessing.get_context("spawn"))
    out_dir = Path(a.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(32) as ex:
        bnds = dict(zip(keys, ex.map(src_bounds, keys)))
    z = a.chunk_zoom
    need = {}
    for k, (x0, y0, x1, y1) in bnds.items():
        ax, ay = lonlat_tile(x0, y1, z)
        bx, by = lonlat_tile(x1, y0, z)
        for x in range(ax, bx + 1):
            for y in range(ay, by + 1):
                need.setdefault((x, y), []).append(k)
    chunks = sorted(need, key=lambda c: (c[1], c[0]))
    if a.chunks:
        only = [tuple(map(int, c.split(","))) for c in a.chunks.split(";")]
        chunks = [c for c in only if c in need]
    refs = {k: sum(k in need[c] for c in chunks) for k in keys}
    log(len(chunks), f"z{z} chunks")
    empty = set()
    for ci, (x, y) in enumerate(chunks):
        out = out_dir / f"{a.aoi}_z{z}_{x}_{y}.tif"
        ks = need[(x, y)]
        if not out.exists():
            todo = [k for k in ks if k not in empty and not (work / "u8" / Path(k).name).exists()]
            with ThreadPoolExecutor(a.dl) as dl:
                futs = [cpu.submit(to_rgba8, str(src), str(work / "u8" / Path(k).name), lohi)
                        for k, src in zip(todo, dl.map(lambda k: fetch(k, work / "src" / Path(k).name), todo))]
                for k, f in zip(todo, futs):
                    if not f.result():
                        empty.add(k)
                    (work / "src" / Path(k).name).unlink()
            have = [work / "u8" / Path(k).name for k in ks if (work / "u8" / Path(k).name).exists()]
            if have:
                vrt = work / f"chunk_{x}_{y}.vrt"
                write_vrt(sorted(have), vrt)
                t0 = time.time()
                cog_copy(vrt, out, a.quality, tile_bounds_m(x, y, z))
                with rasterio.open(out) as r:
                    alpha = rasterio.open(out, overview_level=len(r.overviews(1)) - 1).read(4)
                if alpha.max() == 0:
                    out.unlink()
                    log(f"chunk {ci + 1}/{len(chunks)} {x},{y}: empty")
                else:
                    log(f"chunk {ci + 1}/{len(chunks)} {x},{y}: {out.stat().st_size / 1e6:.0f} MB {time.time() - t0:.0f}s")
        for k in ks:
            refs[k] -= 1
            if refs[k] == 0:
                (work / "u8" / Path(k).name).unlink(missing_ok=True)
    cpu.shutdown()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("aoi")
    ap.add_argument("work")
    ap.add_argument("out")
    ap.add_argument("--stretch", required=True)
    ap.add_argument("--quality", type=int, default=72)
    ap.add_argument("--dl", type=int, default=8)
    ap.add_argument("--cpu", type=int, default=4)
    ap.add_argument("--chunk_zoom", type=int, default=0, help="cut into one COG per tile of this zoom (0: one COG)")
    ap.add_argument("--chunks", default="", help="only these chunks, 'x,y;x,y' (e.g. those holding SpaceNet tiles)")
    ap.add_argument("--decimate", type=int, default=1, help="average d x d source pixels first (whole-strip overview)")
    ap.add_argument("--copy_to", default="", help="copy the finished COG here (e.g. a bucket mount in an HF Job)")
    a = ap.parse_args()
    lohi = json.loads(Path(a.stretch).read_text())[a.aoi]
    work = Path(a.work)
    (work / "src").mkdir(parents=True, exist_ok=True)
    (work / "u8").mkdir(parents=True, exist_ok=True)
    keys = sorted(k for k in list_keys(f"AOIs/{a.aoi}/PS-RGB/") if k.upper().endswith(".TIF") and "_COG" not in k)
    log(a.aoi, len(keys), "strip files")
    if a.chunk_zoom:
        return chunked(a, keys, lohi, work)
    done = []
    todo = [k for k in keys if not (work / "u8" / Path(k).name).exists()]
    done += [work / "u8" / Path(k).name for k in keys if k not in todo]
    # batches of a few files: downloads never run far ahead of conversion, so source files do not pile up on disk
    batch = max(a.dl, a.cpu) * 2
    with ThreadPoolExecutor(a.dl) as dl, ProcessPoolExecutor(a.cpu, mp_context=multiprocessing.get_context("spawn")) as cpu:
        for b0 in range(0, len(todo), batch):
            ks = todo[b0:b0 + batch]
            srcs = list(dl.map(lambda k: fetch(k, work / "src" / Path(k).name), ks))
            futs = [cpu.submit(to_rgba8, str(src), str(work / "u8" / Path(k).name), lohi, a.decimate) for k, src in zip(ks, srcs)]
            for k, src, f in zip(ks, srcs, futs):
                if f.result():
                    done.append(work / "u8" / Path(k).name)
                src.unlink()
            log(f"converted {min(b0 + batch, len(todo))}/{len(todo)}")
    vrt = work / f"{a.aoi}.vrt"
    write_vrt(sorted(done), vrt)
    t0 = time.time()
    cog_copy(vrt, a.out, a.quality)
    with rasterio.open(a.out) as r:
        log("COG", a.out, r.width, "x", r.height, "overviews", r.overviews(1), f"{Path(a.out).stat().st_size / 1e9:.2f} GB",
            f"{time.time() - t0:.0f}s")
    if a.copy_to:
        Path(a.copy_to).mkdir(parents=True, exist_ok=True)
        shutil.copy(a.out, Path(a.copy_to) / Path(a.out).name)
        log("copied to", a.copy_to)


if __name__ == "__main__":
    main()
