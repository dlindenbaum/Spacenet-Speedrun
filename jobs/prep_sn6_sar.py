# /// script
# requires-python = ">=3.10"
# dependencies = ["rasterio", "numpy", "opencv-python-headless", "tqdm"]
# ///
"""HF Job (CPU): SpaceNet 6 SAR-Intensity tiles for exactly the tiles of our geographic SN6 split.

The SAR tiles share the PS-RGB tiles' grid (same 900 x 900 px, 0.5 m, EPSG:32631 transform and no-data mask), so the
existing labels (xds/sn6/labels.json, in the 0.3 m frame of the resampled optical tiles) and the leakage-free
geographic split are reused unchanged. Each tile is stored at its native 0.5 m; the training job resamples it to the
0.3 m frame with the same cubic resize as the optical tiles.

Channels: the four polarisations are already in decibels. HV and VH are near-identical (reciprocity), so three
channels are kept, HH, (HV+VH)/2, VV, which lines up with RGB-pretrained encoders and lets optical checkpoints run on
SAR unchanged. Each channel gets one fixed 1-99 % stretch over a sample of training tiles (the sensor is calibrated,
so no per-tile or per-strip stretch), mapped to 1..255; 0 stays no-data.

Output (in the mounted bucket): <out>/{train,test}.npy uint8 (N, 900, 900, 3), {train,test}.json tile ids,
meta.json per tile {strip, orient, bounds (UTM 31N), split}, stretch.json.
orient is the SAR_orientations.txt flag of the tile's strip (0/1: the strip was imaged looking north or south).
"""
import argparse
import json
import os
import re
import shutil
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from tqdm import tqdm

S3 = "https://spacenet-dataset.s3.amazonaws.com/spacenet/SN6_buildings/train/AOI_11_Rotterdam"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def fetch(url, tries=6):
    for i in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=180).read()
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def read_sar(tid):
    """tid like 20190804111224_20190804111453_tile_8679 -> float32 (4, 900, 900), bounds."""
    b = fetch(f"{S3}/SAR-Intensity/SN6_Train_AOI_11_Rotterdam_SAR-Intensity_{tid}.tif")
    with rasterio.MemoryFile(b) as m, m.open() as r:
        return r.read().astype(np.float32), tuple(r.bounds)


def three(a):
    return np.stack([a[0], (a[1] + a[2]) / 2, a[3]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xds", default="/sn2/xds/sn6")
    ap.add_argument("--out", default="/out/sn6_sar")
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    final = Path(args.out)
    final.mkdir(parents=True, exist_ok=True)
    out = Path("/tmp/sn6_sar")  # build locally (random writes), copy to the bucket mount at the end
    out.mkdir(parents=True, exist_ok=True)
    splits = json.loads((Path(args.xds) / "splits.json").read_text())
    orient = dict(l.split() for l in fetch(f"{S3}/SummaryData/SAR_orientations.txt").decode().splitlines() if l.strip())
    tid = lambda i: i[len("sn6_"):]
    strip = lambda i: re.match(r"sn6_(\d+_\d+)_tile", i).group(1)

    # fixed stretch from up to 80 training tiles spread over strips
    train = splits["train"][: args.limit or None]
    sample = train[:: max(1, len(train) // 80)][:80]
    with ThreadPoolExecutor(args.workers) as ex:
        arrs = [three(a) for a, _ in ex.map(lambda i: read_sar(tid(i)), sample)]
    px = np.concatenate([a.reshape(3, -1)[:, ::7] for a in arrs], 1)
    valid = px.sum(0) > 0
    lo, hi = np.percentile(px[:, valid], 1, axis=1), np.percentile(px[:, valid], 99, axis=1)
    log("stretch lo", lo.round(2).tolist(), "hi", hi.round(2).tolist(), "from", len(sample), "tiles")
    (out / "stretch.json").write_text(json.dumps(dict(lo=lo.tolist(), hi=hi.tolist(), channels=["HH", "(HV+VH)/2", "VV"],
                                                       n_tiles=len(sample))))
    del arrs, px

    meta = {}
    for split in ("test", "train"):
        ids = splits[split][: args.limit or None]
        arr = np.lib.format.open_memmap(out / f"{split}.npy.tmp", mode="w+", dtype=np.uint8, shape=(len(ids), 900, 900, 3))

        def proc(k):
            i = ids[k]
            a, bnds = read_sar(tid(i))
            z = a.sum(0) == 0
            x = (three(a) - lo[:, None, None]) / (hi - lo)[:, None, None]
            x = (np.clip(x, 0, 1) * 254 + 1).astype(np.uint8)
            x[:, z] = 0
            arr[k] = x.transpose(1, 2, 0)
            return i, dict(split=split, strip=strip(i), orient=int(orient[strip(i)]), bounds=[round(v, 2) for v in bnds],
                           nodata_frac=round(float(z.mean()), 4))

        with ThreadPoolExecutor(args.workers) as ex:
            for i, m in tqdm(ex.map(proc, range(len(ids))), total=len(ids), desc=split, mininterval=15):
                meta[i] = m
        arr.flush()
        del arr
        os.replace(out / f"{split}.npy.tmp", out / f"{split}.npy")
        (out / f"{split}.json").write_text(json.dumps(ids))
        log(split, len(ids), "tiles written")
    (out / "meta.json").write_text(json.dumps(meta))
    o = [m["orient"] for m in meta.values()]
    log("orient=1 share", round(float(np.mean(o)), 3), "copying to", final)
    for f in sorted(out.iterdir()):
        shutil.copyfile(f, final / f.name)
        log("copied", f.name, f.stat().st_size // 2**20, "MB")
    log("done")


if __name__ == "__main__":
    main()
