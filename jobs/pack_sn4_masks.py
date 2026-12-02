# /// script
# dependencies = ["numpy", "opencv-python-headless", "shapely>=2"]
# ///
"""HF Job (CPU): pre-render the SN4 training masks once, at the model's internal scale, as PNG-compressed bitmasks.

At 2x internal scale the masks of all ~25.6 k training tiles are 1800 x 1800 each, 79 GB as raw arrays: together with
the images they no longer fit a 142 GB A100 job, and rendering them took ~10 min of every training job. Compressed,
they are ~1-2 GB and load in about a minute.

Output: <xds>/masks_s<scale*10>/shard_NNN.pkl, each a dict {tile id: PNG bytes of the uint8 bitmask
(bit0 body, bit1 border, bit2 contact)}, plus index.json {tile id: shard}.
"""
import argparse
import json
import pickle
import struct
import time
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

XDS = None
SCALE = 2.0
TILE = 650


# verbatim copy of train_seg.render_masks (kept here so this CPU job does not need torch)
def render_masks(polys, hw=None):
    """polys in tile-px coords -> uint8 bitmask at SCALE x res: bit0 body, bit1 border, bit2 contact.
    hw = (H, W) of the tile in pixels (default 650x650)."""
    if isinstance(polys, tuple) and len(polys) == 2 and isinstance(polys[1], tuple):
        polys, hw = polys
    H, W = hw or (TILE, TILE)
    MH, MW = int(round(H * SCALE)), int(round(W * SCALE))
    body = np.zeros((MH, MW), np.uint8)
    border = np.zeros((MH, MW), np.uint8)
    count = np.zeros((MH, MW), np.uint8)
    k3 = np.ones((3, 3), np.uint8)
    for p in polys:
        ext = (np.asarray(p.exterior.coords)[:, :2] * SCALE).round().astype(np.int32)
        m = np.zeros((MH, MW), np.uint8)
        cv2.fillPoly(m, [ext], 1)
        for r in p.interiors:
            cv2.fillPoly(m, [(np.asarray(r.coords)[:, :2] * SCALE).round().astype(np.int32)], 0)
        if m.sum() == 0:
            continue
        body |= m
        border |= m - cv2.erode(m, k3, iterations=2)
        count += cv2.dilate(m, k3, iterations=3)
    contact = ((count > 1) & (body == 0) | (count > 1) & (border > 0)).astype(np.uint8)
    return body | (border << 1) | (contact << 2)



def png_hw(path):
    with open(path, "rb") as f:
        head = f.read(24)
    w, h = struct.unpack(">II", head[16:24])
    return h, w


def work(args):
    tid, wkts = args
    from shapely import wkt as W
    h, w = png_hw(XDS / "images" / f"{tid}.png")
    m = render_masks(([W.loads(s) for s in wkts], (h, w)))
    ok, buf = cv2.imencode(".png", m, [cv2.IMWRITE_PNG_COMPRESSION, 3])
    assert ok
    return tid, buf.tobytes()


def main():
    global XDS, SCALE
    ap = argparse.ArgumentParser()
    ap.add_argument("--xds", default="/out/xds/sn4n")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--shard", type=int, default=1000)
    ap.add_argument("--workers", type=int, default=32)
    a = ap.parse_args()
    t0 = time.time()
    XDS = Path(a.xds)
    SCALE = a.scale
    cv2.setNumThreads(1)
    labels = json.loads((XDS / "labels.json").read_text())
    ids = json.loads((XDS / "splits.json").read_text())["train"]
    out = XDS / f"masks_s{int(round(a.scale * 10))}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"{len(ids)} training tiles, scale {a.scale}, -> {out}", flush=True)
    index, shard, k, nbytes = {}, {}, 0, 0
    with Pool(a.workers) as pool:
        for n, (tid, b) in enumerate(pool.imap(work, ((i, labels[i]) for i in ids), chunksize=8), 1):
            shard[tid] = b
            index[tid] = k
            nbytes += len(b)
            if len(shard) == a.shard or n == len(ids):
                (out / f"shard_{k:03d}.pkl").write_bytes(pickle.dumps(shard, protocol=5))
                print(f"shard {k} ({n}/{len(ids)}) {nbytes / 1e9:.2f} GB {time.time() - t0:.0f}s", flush=True)
                shard, k = {}, k + 1
    (out / "index.json").write_text(json.dumps({"scale": a.scale, "tiles": index}))
    # read-back check: one shard, decoded
    t = time.time()
    s = pickle.loads((out / "shard_000.pkl").read_bytes())
    m = cv2.imdecode(np.frombuffer(next(iter(s.values())), np.uint8), cv2.IMREAD_UNCHANGED)
    print("read-back", len(s), "masks", m.shape, m.dtype, int(m.max()), f"{time.time() - t:.1f}s", flush=True)
    print("done", f"{time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
