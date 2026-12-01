# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "torchvision", "timm>=1.0.9", "segmentation-models-pytorch>=0.4",
#   "opencv-python-headless", "shapely>=2", "scikit-image", "numpy", "rasterio", "pyproj", "pyarrow>=15",
# ]
# ///
"""HF Job (GPU): adapt the SN6 single-pol SAR model to spaceborne Umbra / Capella over Las Vegas, with Overture
footprints as labels, on ground that is never scored.

Ground split (identical to jobs/sar_vegas_fuse.py): 500 m cells on the fusion grid, md5(cell) -> test (1) or not (0).
Cells that are not test are split again by a second hash: 'train' (75 %) and 'tune' (25 %, held out here and used by
the fusion job to pick watershed thresholds). Training uses train cells only; test and tune ground (+ a 50 m buffer)
is blanked in the images and its buildings are dropped from the labels.

Labels are placed in each collect's own GEC geometry: a footprint vertex at true ground position x appears at
x + d(x) + s, with d the DEM terrain displacement toward the satellite and s the collect's residual registration shift
(both from the fusion job's registration.json and the same smoothed Copernicus DEM). Samples are then built exactly
like inference windows (jobs/sar_vegas_infer.py): rotated so the satellite is at the top, 1000 px at 0.5 m, resized to
SN6's 0.3 m frame; only left-right flips and small rotations are used as augmentation.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(2)
GX0, GY1, RES = 659000.0, 4003500.0, 0.5
CRS = "EPSG:32611"
CELL = 1000
WIN = 1000
T = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def split_of(cid):
    return int(hashlib.md5(f"{cid}sarvegas".encode()).hexdigest(), 16) % 2


@__import__("functools").lru_cache(maxsize=None)
def role_of(cid):
    """test / tune / train for a cell id."""
    if split_of(cid) == 1:
        return "test"
    return "tune" if int(hashlib.md5(f"{cid}sarvegas-tune".encode()).hexdigest(), 16) % 4 == 0 else "train"


def main():
    global T
    import pyarrow.parquet as pq
    import rasterio
    import torch
    from pyproj import Transformer
    from shapely import affinity, wkt
    from shapely.geometry import Polygon
    from shapely.ops import transform

    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/sn2")
    ap.add_argument("--probs", default="/out/sar_vegas/probs")
    ap.add_argument("--registration", default="/out/sar_vegas/fused_v2/registration.json")
    ap.add_argument("--collects", default="/out/sar_vegas/collects.json")
    ap.add_argument("--overture", default="/out/sar_vegas/overture_vegas_sar_area.parquet")
    ap.add_argument("--dem", default="https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N36_00_W116_00_DEM/"
                                     "Copernicus_DSM_COG_10_N36_00_W116_00_DEM.tif")
    ap.add_argument("--init_from", default="/out/sn6sar_anypol_20k/model.pt")
    ap.add_argument("--encoder", default="tu-convnext_base.fb_in22k_ft_in1k")
    ap.add_argument("--run", default="sarvegas_ft")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--steps", type=int, default=8000)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--rot_jitter", type=float, default=10)
    args = ap.parse_args()
    t0 = time.time()
    sys.path.insert(0, str(Path(args.data) / "code"))
    import train_seg as _T  # noqa
    T = _T
    T.SCALE = 1.5
    sys.path.insert(0, "/tmp")

    cols = {c["name"]: c for c in json.loads(Path(args.collects).read_text())}
    reg = json.loads(Path(args.registration).read_text())
    allnames = sorted(n for n in cols if (Path(args.probs) / f"{n}.tif").exists())
    crops = {n: json.loads((Path(args.probs) / f"{n}.json").read_text())["crop"] for n in allnames}
    G0 = (min(c[0] for c in crops.values()), min(c[1] for c in crops.values()))  # same origin as the fusion job
    names = [n for n in allnames if n in reg and "excluded" not in reg[n]]
    log(len(names), "collects for training, grid origin", G0)

    # DEM (same smoothing as the fusion job), 10 m on the global grid
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, reproject
    R1 = max(c[0] + c[2] for c in crops.values()) + 40
    C1 = max(c[1] + c[3] for c in crops.values()) + 40
    dem10 = np.zeros((R1 // 20 + 1, C1 // 20 + 1), np.float32)
    with rasterio.open(args.dem) as src:
        reproject(rasterio.band(src, 1), dem10, dst_transform=Affine(10, 0, GX0, 0, -10, GY1), dst_crs=CRS,
                  resampling=Resampling.bilinear)
    dem10 = cv2.GaussianBlur(dem10, (0, 0), 25)

    def dem_at(r, c):  # global-grid px -> height (bilinear on the 10 m grid)
        return cv2.remap(dem10, (c / 20).astype(np.float32).reshape(-1, 1), (r / 20).astype(np.float32).reshape(-1, 1),
                         cv2.INTER_LINEAR).ravel()

    # Overture in global-grid pixels, with each building's cell role (by centroid) and whether it touches test/tune
    tr = Transformer.from_crs(4326, 32611, always_xy=True).transform
    polys = []
    for s in pq.read_table(args.overture, columns=["wkt"]).to_pydict()["wkt"]:
        g = transform(tr, wkt.loads(s))
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            xy = np.asarray(p.exterior.coords)[:, :2]
            polys.append(np.stack([(GY1 - xy[:, 1]) / RES, (xy[:, 0] - GX0) / RES], 1))  # (row, col) global px

    def cell_role(r, c):
        return role_of(int((r - G0[0]) // CELL) * 1000 + int((c - G0[1]) // CELL))

    buf = 100  # px = 50 m
    keep = []
    for rc in polys:
        roles = {cell_role(r, c) for r, c in [(rc[:, 0].min() - buf, rc[:, 1].min() - buf), (rc[:, 0].min() - buf, rc[:, 1].max() + buf),
                                               (rc[:, 0].max() + buf, rc[:, 1].min() - buf), (rc[:, 0].max() + buf, rc[:, 1].max() + buf)]}
        if roles == {"train"}:
            keep.append(rc)
    log("Overture buildings usable for training", len(keep), "of", len(polys))

    # per collect: training windows in the inference geometry
    imgs, plist = [], []
    for n in names:
        c = cols[n]
        with rasterio.open(Path(args.probs) / f"{n}.tif") as r:
            img = r.read(4)
        r0, c0, h, w = crops[n]
        rg = reg[n]
        s0, s1 = rg["residual_shift_m"][0] / RES, rg["residual_shift_m"][1] / RES
        az = math.radians(c["sat_az"])
        cot = 1 / math.tan(math.radians(c["incidence"]))
        href = rg.get("h_ref", 0.0)
        umbra = c["sensor"] == "umbra"

        def to_gec(rc):  # global px (row, col) of a true position -> crop px (row, col) in the GEC image
            d = (dem_at(rc[:, 0], rc[:, 1]) - href) * cot / RES if umbra else np.zeros(len(rc))
            return np.stack([rc[:, 0] - r0 - d * math.cos(az) + s0, rc[:, 1] - c0 + d * math.sin(az) + s1], 1)

        # blank everything that is not train ground (test / tune cells + 50 m buffer), mapped into the GEC frame
        gy, gx = np.mgrid[0:h:20, 0:w:20]
        role_ok = np.zeros(gy.shape, np.uint8)
        for i in range(gy.shape[0]):
            for j in range(gy.shape[1]):
                rr, cc = gy[i, j] + r0 - s0, gx[i, j] + c0 - s1  # approx. true position (terrain shift < cell size)
                role_ok[i, j] = all(cell_role(rr + a, cc + b) == "train" for a in (-buf, buf) for b in (-buf, buf))
        okm = cv2.resize(role_ok, (w, h), interpolation=cv2.INTER_NEAREST)
        img = img * okm
        P = []
        for rc in keep:
            g = to_gec(rc)
            if g[:, 0].max() < 0 or g[:, 1].max() < 0 or g[:, 0].min() >= h or g[:, 1].min() >= w:
                continue
            P.append(g[:, ::-1])  # (x=col, y=row)
        # rotate image and polygons like inference
        M = cv2.getRotationMatrix2D((w / 2, h / 2), c["sat_az"], 1.0)
        cs, sn = abs(M[0, 0]), abs(M[0, 1])
        nw, nh = int(h * sn + w * cs) + 2, int(h * cs + w * sn) + 2
        M[0, 2] += nw / 2 - w / 2
        M[1, 2] += nh / 2 - h / 2
        rot = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
        rv = cv2.warpAffine((img > 0).astype(np.uint8), M, (nw, nh), flags=cv2.INTER_NEAREST)
        rot[rv == 0] = 0
        PR = [np.c_[p, np.ones(len(p))] @ M.T for p in P]
        bb = np.array([[q[:, 0].min(), q[:, 0].max(), q[:, 1].min(), q[:, 1].max()] for q in PR]) if PR else np.zeros((0, 4))
        n_win = 0
        for y in range(0, nh - WIN // 2, WIN // 2):
            for x in range(0, nw - WIN // 2, WIN // 2):
                win = rot[y:y + WIN, x:x + WIN]
                if win.shape != (WIN, WIN) or (win[::10, ::10] > 0).mean() < 0.4:
                    continue
                ps = []
                hit = np.where((bb[:, 1] >= x) & (bb[:, 0] <= x + WIN) & (bb[:, 3] >= y) & (bb[:, 2] <= y + WIN))[0] if len(bb) else []
                for qi in hit:
                    q = PR[qi]
                    pg = Polygon((q - [x, y]) * (5 / 3))
                    if pg.is_valid and pg.area > 0:
                        ps.append(pg)
                if not ps:
                    continue
                imgs.append(cv2.resize(win, (WIN * 5 // 3, WIN * 5 // 3), interpolation=cv2.INTER_CUBIC))
                plist.append(ps)
                n_win += 1
        log(n[-30:], "windows", n_win, f"{time.time() - t0:.0f}s")
    log("training windows", len(imgs), "buildings", sum(len(p) for p in plist))

    from multiprocessing import Pool
    S = WIN * 5 // 3
    with Pool(os.cpu_count()) as pool:
        masks = pool.map(T.render_masks, [(p, (S, S)) for p in plist], chunksize=4)
    masks = [cv2.imencode(".png", m)[1].tobytes() for m in masks]
    del plist

    class DS(torch.utils.data.Dataset):
        def __len__(self):
            return args.steps * args.bs

        def __getitem__(self, i):
            rng = np.random.default_rng()
            k = rng.integers(len(imgs))
            img, msk = imgs[k], cv2.imdecode(np.frombuffer(masks[k], np.uint8), cv2.IMREAD_UNCHANGED)
            s = T.SCALE * rng.uniform(0.8, 1.25)
            src = min(int(args.crop / s), S)
            for _ in range(10):
                y0, x0 = rng.integers(0, S - src + 1), rng.integers(0, S - src + 1)
                if (img[y0:y0 + src:8, x0:x0 + src:8] > 0).mean() > 0.5:
                    break
            im = cv2.resize(img[y0:y0 + src, x0:x0 + src], (args.crop, args.crop), interpolation=cv2.INTER_LINEAR)
            mk = cv2.resize(msk[int(y0 * T.SCALE):int((y0 + src) * T.SCALE), int(x0 * T.SCALE):int((x0 + src) * T.SCALE)],
                            (args.crop, args.crop), interpolation=cv2.INTER_NEAREST)
            if rng.random() < 0.5:
                im, mk = im[:, ::-1], mk[:, ::-1]
            if args.rot_jitter:
                M = cv2.getRotationMatrix2D((args.crop / 2, args.crop / 2), rng.uniform(-args.rot_jitter, args.rot_jitter), 1)
                im = cv2.warpAffine(np.ascontiguousarray(im), M, (args.crop, args.crop), flags=cv2.INTER_LINEAR)
                mk = cv2.warpAffine(np.ascontiguousarray(mk), M, (args.crop, args.crop), flags=cv2.INTER_NEAREST)
            im = im.astype(np.float32) / 255.0
            if rng.random() < 0.8:
                im = np.clip((im - 0.5) * rng.uniform(0.85, 1.15) + 0.5 + rng.uniform(-0.07, 0.07), 0, 1)
            x = np.repeat(im[None], 3, 0)
            x = (x - T.MEAN[:, None, None]) / T.STD[:, None, None]
            y = np.stack([(mk >> b) & 1 for b in range(3)]).astype(np.float32)
            return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), torch.from_numpy(y.copy())

    model = T.build_model(args.encoder).cuda().to(memory_format=torch.channels_last)
    model.load_state_dict(torch.load(args.init_from, map_location="cuda"))
    dl = torch.utils.data.DataLoader(DS(), batch_size=args.bs, num_workers=args.workers, drop_last=True,
                                     pin_memory=True, persistent_workers=True, prefetch_factor=4)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    model.train()
    out_dir = Path(args.out) / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    tl, run_loss = time.time(), 0.0
    for step, (x, y) in enumerate(dl):
        x = x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)
        y = y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        loss = T.loss_fn(logits.float(), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run_loss += loss.item()
        if (step + 1) % 200 == 0:
            el = time.time() - tl
            log(f"step {step + 1}/{args.steps} loss {run_loss / 200:.4f} {(step + 1) / el:.2f} it/s")
            run_loss = 0.0
    torch.save(model.state_dict(), out_dir / "model.pt")
    (out_dir / "config.json").write_text(json.dumps(dict(vars(args), windows=len(imgs), buildings_used=len(keep),
                                                         minutes=round((time.time() - t0) / 60, 1))))
    log("saved", out_dir / "model.pt", f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
