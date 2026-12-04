# /// script
# dependencies = ["numpy", "pandas", "rasterio", "shapely>=2", "pillow"]
# ///
"""HF Job (CPU): SpaceNet 3 road tiles in the same 8-bit format as our SpaceNet 2 chips.

For every labelled SN3 tile in the joint split (scripts/prepare_sn3_split.py):
  * the 16-bit PS-RGB tile (1300 x 1300, 0.3 m) is stretched with the *SN2* per-city stretch
    (stretch.json, same formula as scripts/prepare_dataset.py), so wherever a tile overlaps an SN2 chip the
    8-bit pixels are byte-identical to the SN2 PNG; this is checked on a sample and recorded in meta.json;
  * road centre-lines (WKT_Pix in SN3_roads_train_<AOI>_road_labels.csv) are stored per tile.
Output (<out>): shards/<AOI>.npy (N x 1300 x 1300 x 3 uint8) + shards/<AOI>.json (tile ids),
road_labels.json {tile id: [[[x, y], ...], ...]}, meta.json.
Note that SN3 tile ids (e.g. AOI_2_Vegas_img885) reuse the SN2 naming scheme but are a different namespace.
"""
import argparse
import json
import os
import random
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from shapely import wkt

BUCKET = "https://spacenet-dataset.s3.amazonaws.com"
AOIS = ["AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai", "AOI_5_Khartoum"]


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/sn2")
    ap.add_argument("--out", default="/out/sn3")
    ap.add_argument("--workers", type=int, default=24)
    args = ap.parse_args()
    root, out = Path(args.data), Path(args.out)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    split = json.loads((root / "sn3" / "joint_split.json").read_text())
    stretch = json.loads((root / "stretch.json").read_text())
    ids_all = sorted(split["road_train"] + split["road_tune"] + split["road_test"])
    labels, meta = {}, {"identity_check": {}, "n_tiles": {}}
    for a in AOIS:
        t0 = time.time()
        df = pd.read_csv(pd.io.common.BytesIO(fetch(f"{BUCKET}/spacenet/SN3_roads/train/{a}/"
                                                    f"SN3_roads_train_{a}_road_labels.csv")))
        for i, w in zip(df.ImageId, df.WKT_Pix):
            g = wkt.loads(w)
            labels.setdefault(i, [])
            if not g.is_empty:
                labels[i].append([[round(x, 2), round(y, 2)] for x, y in list(g.coords)])
        ids = [i for i in ids_all if i.startswith(a + "_")]
        lo = np.array([s[0] for s in stretch[a]], np.float32)
        hi = np.array([s[1] for s in stretch[a]], np.float32)
        local = Path("/tmp") / f"{a}.npy"
        arr = np.lib.format.open_memmap(local, mode="w+", dtype=np.uint8, shape=(len(ids), 1300, 1300, 3))

        def proc(k):
            i = ids[k]
            img = i.split("_img")[1]
            b = fetch(f"{BUCKET}/spacenet/SN3_roads/train/{a}/PS-RGB/SN3_roads_train_{a}_PS-RGB_img{img}.tif")
            with rasterio.MemoryFile(b) as m, m.open() as r:
                x = r.read().astype(np.float32)
            assert x.shape == (3, 1300, 1300), (i, x.shape)
            z = x.sum(0) == 0
            x = (x - lo[:, None, None]) / (hi - lo)[:, None, None]
            x = (np.clip(x, 0, 1) * 254 + 1).astype(np.uint8)
            x[:, z] = 0
            arr[k] = x.transpose(1, 2, 0)
            if (k + 1) % 200 == 0:
                log(a, k + 1, "/", len(ids))

        with ThreadPoolExecutor(args.workers) as ex:
            list(ex.map(proc, range(len(ids))))
        arr.flush()
        # byte-identity with the SN2 chips on a sample of quadrants
        rnd = random.Random(0)
        quads = [(k, r, c, split["quads"][i][r][c]) for k, i in enumerate(ids) for r in (0, 1) for c in (0, 1)
                 if split["quads"][i][r][c]]
        same = tot = 0
        for k, r, c, chip in rnd.sample(quads, min(60, len(quads))):
            p = root / "images" / a / f"{chip}.png"
            if not p.exists():
                continue
            ref = np.asarray(Image.open(p).convert("RGB"))
            tot += 1
            same += int(np.array_equal(ref, arr[k, 650 * r:650 * r + 650, 650 * c:650 * c + 650]))
        meta["identity_check"][a] = [same, tot]
        meta["n_tiles"][a] = len(ids)
        log(a, "tiles", len(ids), "identical quadrants", same, "/", tot, f"{time.time() - t0:.0f}s")
        del arr
        os.system(f"cp {local} {out / 'shards' / f'{a}.npy'} && rm {local}")
        (out / "shards" / f"{a}.json").write_text(json.dumps(ids))
    labels = {i: labels.get(i, []) for i in ids_all}
    meta["tiles_without_roads"] = sum(1 for v in labels.values() if not v)
    (out / "road_labels.json").write_text(json.dumps(labels))
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    log("done", meta)


if __name__ == "__main__":
    main()
