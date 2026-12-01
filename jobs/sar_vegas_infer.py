# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "torchvision", "timm>=1.0.9", "segmentation-models-pytorch>=0.4",
#   "opencv-python-headless", "shapely>=2", "scikit-image", "numpy", "rasterio", "pyproj",
# ]
# ///
"""HF Job (GPU): the SN6-trained SAR building model on spaceborne Capella / Umbra collects over Las Vegas.

Each collect is put on one common ground grid (UTM 11N, 0.5 m, the SN6 resolution) so collects can be fused later:
  1. intensity (DN^2) is reprojected onto the grid by area averaging (Umbra GEC 0.21 m, Capella GEO 0.35 m -> 0.5 m,
     which also averages speckle: ~4 looks for Umbra);
  2. dB, then mapped to the SN6 8-bit scale of the same polarisation (SN6's stretch is linear in dB):
       --match linear   a linear map of dB that puts the collect's --match_q quantiles on SN6's
       --match cdf      full histogram matching
  3. rotated so the direction to the satellite points up: the SN6 aligned frame has the sensor at the top (measured
     on SN6: building sides facing north are brighter in orientation-0 strips). view:azimuth (scene -> satellite,
     clockwise from north) is the rotation angle;
  4. the model runs on 1000 px (500 m) windows with a 100 px margin, each resized to SN6's 0.3 m frame exactly like the
     SN6 tiles (x5/3) and then to the model's internal 0.2 m (x1.5); optional left-right flip TTA (keeps the look
     direction);
  5. the probability maps are rotated back onto the ground grid.
Output per collect: <out>/<name>.tif, 4 bands uint8 (body, border, contact probability x255; matched SAR image),
ground grid crop, EPSG:32611; nodata 0 in band 4. Plus <out>/<name>.json (crop, timing, matching parameters).
"""
import argparse
import json
import math
import os
import shutil
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import rasterio
from rasterio.transform import Affine
from rasterio.warp import Resampling, reproject, transform_bounds

cv2.setNumThreads(4)
GX0, GY1, RES = 659000.0, 4003500.0, 0.5  # global ground grid (UTM 11N), all crops are integer offsets of it
CRS = "EPSG:32611"
WIN, MARGIN = 1000, 100
CORE = WIN - 2 * MARGIN
T = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def download(url, dst):
    for i in range(5):
        try:
            with urllib.request.urlopen(url, timeout=600) as r, open(dst, "wb") as f:
                shutil.copyfileobj(r, f, 1 << 24)
            return
        except Exception as e:
            log("download retry", i, e)
            time.sleep(5 * (i + 1))
    raise RuntimeError(url)


def grid_crop(bounds_utm, region_utm=None):
    l, b, r, t = bounds_utm
    if region_utm:
        l, b, r, t = max(l, region_utm[0]), max(b, region_utm[1]), min(r, region_utm[2]), min(t, region_utm[3])
    c0, c1 = int(math.floor((l - GX0) / RES)), int(math.ceil((r - GX0) / RES))
    r0, r1 = int(math.floor((GY1 - t) / RES)), int(math.ceil((GY1 - b) / RES))
    return r0, c0, r1 - r0, c1 - c0


def to_ground(path, region_utm=None):
    """-> intensity float32 on the ground grid crop, (row0, col0)."""
    with rasterio.open(path) as src:
        bu = transform_bounds(src.crs, CRS, *src.bounds)
        r0, c0, h, w = grid_crop(bu, region_utm)
        a = src.read(1).astype(np.float32)
        a *= a
        dst = np.zeros((h, w), np.float32)
        reproject(a, dst, src_transform=src.transform, src_crs=src.crs, src_nodata=0,
                  dst_transform=Affine(RES, 0, GX0 + c0 * RES, 0, -RES, GY1 - r0 * RES), dst_crs=CRS, dst_nodata=0,
                  resampling=Resampling.average, num_threads=8)
    return dst, (r0, c0)


def sn6_reference(sar_dir, ch):
    """SN6 8-bit values of one channel (0 HH, 2 VV) over valid pixels of a sample of training tiles."""
    arr = np.load(Path(sar_dir) / "train.npy", mmap_mode="r")
    v = np.concatenate([np.asarray(arr[k])[::4, ::4, ch].ravel() for k in range(0, len(arr), 15)])
    return v[v > 0].astype(np.float32)


def match(intensity, ref, how, q):
    valid = intensity > 0
    db = np.zeros_like(intensity)
    db[valid] = 10 * np.log10(intensity[valid])
    v = db[valid][::7]
    if how == "linear":
        qa, qb = np.percentile(v, q), np.percentile(ref, q)
        a = (qb[1] - qb[0]) / max(qa[1] - qa[0], 1e-6)
        out = (db - qa[0]) * a + qb[0]
        params = dict(how=how, q=q, db_q=qa.round(3).tolist(), sn6_q=qb.round(2).tolist())
    else:
        ps = np.linspace(0, 100, 1001)
        out = np.interp(db, np.percentile(v, ps), np.percentile(ref, ps))
        params = dict(how=how)
    out = np.clip(np.round(out), 1, 255).astype(np.uint8)
    out[~valid] = 0
    return out, params


def rotation(h, w, angle):
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sin + w * cos) + 2, int(h * cos + w * sin) + 2
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return M, nh, nw


def predict_window(model, win_u8, tta):
    """win_u8 (WIN, WIN) uint8 at 0.5 m -> probs (3, WIN, WIN) float32 at 0.5 m."""
    import torch
    im = cv2.resize(win_u8, (WIN * 5 // 3, WIN * 5 // 3), interpolation=cv2.INTER_CUBIC)  # SN6 0.3 m frame
    h = int(round(im.shape[0] * T.SCALE))
    im = cv2.resize(im, (h, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = np.repeat(im[None], 3, 0)
    x = (x - T.MEAN[:, None, None]) / T.STD[:, None, None]
    ph = (h + 31) // 32 * 32
    xp = np.zeros((3, ph, ph), np.float32)
    xp[:, :h, :h] = x
    xt = torch.from_numpy(xp).cuda()[None]
    xs = torch.cat([xt, xt.flip(-1)]) if tta else xt
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        o = model(xs.contiguous(memory_format=torch.channels_last)).float().sigmoid()
    p = (o[0] + o[1].flip(-1)) / 2 if tta else o[0]
    p = p[:, :h, :h].cpu().numpy().transpose(1, 2, 0)
    return cv2.resize(p, (WIN, WIN), interpolation=cv2.INTER_AREA).transpose(2, 0, 1)


def main():
    global T
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/sn2")
    ap.add_argument("--collects", default="/out/sar_vegas/collects.json")
    ap.add_argument("--names", default="", help="comma list of collect names (default all)")
    ap.add_argument("--model", default="/out/sn6sar_anypol_20k/model.pt")
    ap.add_argument("--encoder", default="tu-convnext_base.fb_in22k_ft_in1k")
    ap.add_argument("--sar_dir", default="/out/sn6_sar")
    ap.add_argument("--out", default="/out/sar_vegas/probs")
    ap.add_argument("--region", default="", help="lon0,lat0,lon1,lat1: only infer inside (smoke tests)")
    ap.add_argument("--match", default="linear", choices=["linear", "cdf"])
    ap.add_argument("--match_q", default="50,99")
    ap.add_argument("--angle_sign", type=float, default=1.0, help="diagnostics: -1 flips the rotation direction")
    ap.add_argument("--tta", type=int, default=0)
    ap.add_argument("--skip_existing", type=int, default=1)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.data) / "code"))
    import train_seg as _T  # noqa
    T = _T
    T.SCALE = 1.5
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols = json.loads(Path(args.collects).read_text())
    if args.names:
        keep = set(args.names.split(","))
        cols = [c for c in cols if c["name"] in keep]
    region = None
    if args.region:
        lo0, la0, lo1, la1 = map(float, args.region.split(","))
        region = transform_bounds("EPSG:4326", CRS, lo0, la0, lo1, la1)
    refs = {p: sn6_reference(args.sar_dir, {"HH": 0, "VV": 2}[p]) for p in {c["pol"] for c in cols}}
    log("SN6 reference quantiles", {p: np.percentile(r, [1, 50, 99]).tolist() for p, r in refs.items()})
    model = T.build_model(args.encoder).cuda().to(memory_format=torch.channels_last).eval()
    model.load_state_dict(torch.load(args.model, map_location="cuda"))
    q = [float(v) for v in args.match_q.split(",")]

    for c in cols:
        name = c["name"]
        if args.skip_existing and (out / f"{name}.tif").exists():
            log("skip", name)
            continue
        t0 = time.time()
        local = Path("/tmp") / f"{name}.tif"
        download(c["url"], local)
        inten, (r0, c0) = to_ground(local, region)
        local.unlink()
        img, mparams = match(inten, refs[c["pol"]], args.match, q)
        del inten
        h, w = img.shape
        log(name, "ground crop", (r0, c0, h, w), mparams, f"{time.time() - t0:.0f}s")
        angle = args.angle_sign * c["sat_az"]
        M, nh, nw = rotation(h, w, angle)
        rot = cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_LINEAR, borderValue=0)
        rv = cv2.warpAffine((img > 0).astype(np.uint8), M, (nw, nh), flags=cv2.INTER_NEAREST, borderValue=0)
        rot[rv == 0] = 0
        canvas = np.zeros((3, nh, nw), np.uint8)
        pad = np.pad(rot, ((MARGIN, WIN), (MARGIN, WIN)))
        n = 0
        for y in range(0, nh, CORE):
            for x in range(0, nw, CORE):
                win = pad[y:y + WIN, x:x + WIN]
                if (win[MARGIN:-MARGIN:10, MARGIN:-MARGIN:10] > 0).mean() < 0.02:
                    continue
                p = predict_window(model, win, args.tta)[:, MARGIN:MARGIN + CORE, MARGIN:MARGIN + CORE]
                hh, ww = min(CORE, nh - y), min(CORE, nw - x)
                canvas[:, y:y + hh, x:x + ww] = (np.clip(p[:, :hh, :ww], 0, 1) * 255).round().astype(np.uint8)
                n += 1
        del pad, rot
        back = np.stack([cv2.warpAffine(canvas[k], M, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                        borderValue=0) for k in range(3)])
        back[:, img == 0] = 0
        tmp = Path("/tmp") / f"{name}_probs.tif"
        prof = dict(driver="GTiff", width=w, height=h, count=4, dtype="uint8", crs=CRS, compress="deflate",
                    predictor=2, tiled=True, blockxsize=512, blockysize=512,
                    transform=Affine(RES, 0, GX0 + c0 * RES, 0, -RES, GY1 - r0 * RES))
        with rasterio.open(tmp, "w", **prof) as dst:
            dst.write(back, [1, 2, 3])
            dst.write(img, 4)
            dst.set_band_description(4, f"SAR {c['pol']} matched to SN6 8-bit scale")
        shutil.copyfile(tmp, out / f"{name}.tif")
        tmp.unlink()
        info = dict(name=name, crop=[r0, c0, h, w], angle=angle, windows=n, match=mparams, seconds=round(time.time() - t0),
                    model=args.model, tta=args.tta)
        (out / f"{name}.json").write_text(json.dumps(info))
        log(name, "done", n, "windows", f"{time.time() - t0:.0f}s")
    log("all done")


if __name__ == "__main__":
    main()
