# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "numpy", "opencv-python-headless", "rasterio", "shapely>=2", "scikit-image", "pyproj", "pyarrow>=15",
#   "geopandas>=1.0",
# ]
# ///
"""HF Job (CPU): register, fuse and score the per-collect SAR building maps of jobs/sar_vegas_infer.py (Las Vegas).

Registration. Umbra GEC is ellipsoid-corrected: a ground point at height h appears displaced toward the satellite by
(h - h_ref) cot(incidence), and the Las Vegas valley rises ~70 m across these scenes. Each Umbra map is
orthorectified with the Copernicus GLO-30 DEM smoothed to terrain (gaussian, 250 m) using h_ref = the crop's mean
height; the remaining constant offset is fitted by cross-correlating its building probability with Overture on the
TUNE region only (2 m search to +-80 m, then 0.5 m refinement). The terrain-corrected Capella GEO is then fitted to
the fused Umbra map (no labels). Without registration single-look F1 drops from ~0.31 to ~0.05-0.09 (smoke test).

Regions (lon/lat boxes, all intersected with the data footprints):
  tune  Umbra-only ground south of the evaluation box: watershed thresholds and nothing else
  R     the Strip core covered by every collect: single looks, n-look fusion curve
  O     the WorldView-3 strip inside the Capella footprint: SAR vs our optical footprints on the same ground
Scoring: per-building F1 at IoU >= 0.5 against Overture 2026-11-18, one-to-one matching over the whole region,
buildings under 20 m^2 ignored on both sides (the SN6 rule), counted by centroid.
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(2)
GX0, GY1, RES = 659000.0, 4003500.0, 0.5
CRS = "EPSG:32611"
REGIONS = {"tune": (-115.199, 36.0765, -115.143, 36.0850), "R": (-115.199, 36.0870, -115.143, 36.1205),
           "O": (-115.205, 36.1211, -115.1526, 36.1450)}
PP_GRID = [dict(t_mask=tm, t_seed=ts, min_seed=ms) for tm in (0.3, 0.4, 0.5) for ts in (0.5, 0.6, 0.7)
           for ms in (8, 16, 32)]  # min_seed in 0.5 m px (SN6 used 30-120 px at 0.2 m = 5-19 px at 0.5 m)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- grid helpers
def ll_box_to_px(box_ll):
    from rasterio.warp import transform_bounds
    l, b, r, t = transform_bounds("EPSG:4326", CRS, *box_ll)
    return int((GY1 - t) / RES), int((l - GX0) / RES), int(math.ceil((GY1 - b) / RES)), int(math.ceil((r - GX0) / RES))


def read_collect(path):
    import rasterio
    with rasterio.open(path) as r:
        a = r.read()
        r0, c0 = int(round((GY1 - r.transform.f) / RES)), int(round((r.transform.c - GX0) / RES))
    return a[:3], a[3], (r0, c0)


# ---------------------------------------------------------------- post-processing at 0.5 m
def watershed_polys(prob, t_mask, t_seed, min_seed, min_area_px=40, eps=0.7):
    """train_seg.postprocess at 0.5 m/px. prob uint8 or float (3,h,w). Returns pixel-coordinate polygons."""
    from shapely.geometry import Polygon
    from skimage.segmentation import watershed
    p = prob.astype(np.float32) / (255.0 if prob.dtype == np.uint8 else 1.0)
    body, border, contact = p
    seed = (body * (1 - border) * (1 - contact)) > t_seed
    n, markers = cv2.connectedComponents(seed.astype(np.uint8), connectivity=4)
    if n <= 1:
        return []
    sizes = np.bincount(markers.ravel())
    small = sizes < min_seed
    small[0] = False
    markers[small[markers]] = 0
    lab = watershed(-body, markers, mask=(body > t_mask) | (markers > 0))
    out = []
    objs = __import__("scipy.ndimage", fromlist=["find_objects"]).find_objects(lab)
    for l, sl in enumerate(objs, 1):
        if sl is None:
            continue
        m = (lab[sl] == l).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), eps, True)
        if len(c) < 3:
            continue
        q = Polygon(c[:, 0, :].astype(np.float64) + 0.5 + [sl[1].start, sl[0].start])
        if not q.is_valid:
            q = q.buffer(0)
        if q.geom_type == "MultiPolygon":
            q = max(q.geoms, key=lambda g: g.area)
        if q.area >= min_area_px:
            out.append((q, float(body[sl][m > 0].mean())))
    return out


def _win_job(args):
    prob, y0, x0, core, kw = args
    res = []
    for q, conf in watershed_polys(prob, **kw):
        cy, cx = q.centroid.y, q.centroid.x
        if core[0] <= cy < core[2] and core[1] <= cx < core[3]:
            res.append((np.asarray(q.exterior.coords) + [x0, y0], conf))
    return res


def polygonize(prob, offset, kw, pool, mask=None, core=1000, margin=100):
    """Seamless watershed over a (3,H,W) map at grid offset (r0, c0). Returns [(UTM polygon, confidence)]; only
    buildings whose centroid is inside `mask` (H,W bool) if given."""
    from shapely.geometry import Polygon
    _, H, W = prob.shape
    jobs = []
    for y in range(0, H, core):
        for x in range(0, W, core):
            y0, x0 = max(0, y - margin), max(0, x - margin)
            win = prob[:, y0:min(H, y + core + margin), x0:min(W, x + core + margin)]
            if win[0].max() < 0.3 * (255 if win.dtype == np.uint8 else 1):
                continue
            jobs.append((np.ascontiguousarray(win), y0, x0, (y - y0, x - x0, y - y0 + core, x - x0 + core), kw))
    out = []
    for res in pool.map(_win_job, jobs, chunksize=1):
        for ring, conf in res:
            cy, cx = ring[:, 1].mean(), ring[:, 0].mean()
            if mask is not None and not mask[min(H - 1, int(cy)), min(W - 1, int(cx))]:
                continue
            xs = GX0 + (ring[:, 0] + offset[1]) * RES
            ys = GY1 - (ring[:, 1] + offset[0]) * RES
            out.append((Polygon(np.stack([xs, ys], 1)), conf))
    return out


def score(gt, pred, mask, offset):
    """One-to-one IoU >= 0.5 matching over the region (centroid inside mask); 20 m^2 minimum on both sides."""
    from metric import match_tile

    def inside(polys):
        keep = []
        for p in polys:
            c = p.centroid
            r, cc = int((GY1 - c.y) / RES) - offset[0], int((c.x - GX0) / RES) - offset[1]
            if 0 <= r < mask.shape[0] and 0 <= cc < mask.shape[1] and mask[r, cc]:
                keep.append(p)
        return keep
    g, p = inside(gt), inside(pred)
    tp, fp, fn = match_tile(g, p)
    return dict(f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4), precision=round(tp / max(tp + fp, 1), 4),
                recall=round(tp / max(tp + fn, 1), 4), tp=tp, fp=fp, fn=fn)


# ---------------------------------------------------------------- registration
def dem_grid(shape_full, url):
    """Terrain height (m, EGM2008) on the full ground grid at 10 m (DSM smoothed to terrain)."""
    import rasterio
    from rasterio.transform import Affine
    from rasterio.warp import Resampling, reproject
    H, W = shape_full
    h10, w10 = H // 20 + 1, W // 20 + 1
    dst = np.zeros((h10, w10), np.float32)
    with rasterio.open(url) as src:
        reproject(rasterio.band(src, 1), dst, dst_transform=Affine(10, 0, GX0, 0, -10, GY1), dst_crs=CRS,
                  resampling=Resampling.bilinear)
    return cv2.GaussianBlur(dst, (0, 0), 25)  # sigma 250 m: removes buildings from the DSM


def ortho(arr, offset, c, dem10, h_ref=None, shift=(0.0, 0.0), interp=cv2.INTER_LINEAR):
    """Remove the GEC terrain displacement (toward the satellite by (h - h_ref) cot(inc)) and apply a residual shift:
    out(y, x) = in(y + shift[0], x + shift[1]) after the terrain correction (px). arr (k,h,w) or (h,w) on the
    ground grid crop at `offset`."""
    single = arr.ndim == 2
    a = arr[None] if single else arr
    _, h, w = a.shape
    r0, c0 = offset
    hz = cv2.resize(dem10[r0 // 20:(r0 + h) // 20 + 2, c0 // 20:(c0 + w) // 20 + 2], None, fx=20, fy=20,
                    interpolation=cv2.INTER_LINEAR)
    hz = hz[r0 % 20:r0 % 20 + h, c0 % 20:c0 % 20 + w]
    if h_ref is None:
        h_ref = float(hz.mean())
    az, cot = math.radians(c["sat_az"]), 1 / math.tan(math.radians(c["incidence"]))
    d = (hz - h_ref) * cot / RES if c["sensor"] == "umbra" else np.zeros_like(hz)
    gx, gy = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    mx = (gx + d * math.sin(az) + float(shift[1])).astype(np.float32)
    my = (gy - d * math.cos(az) + float(shift[0])).astype(np.float32)
    out = np.stack([cv2.remap(x, mx, my, interp, borderValue=0) for x in a])
    return (out[0] if single else out), h_ref


def xcorr_shift(a, b, max_px):
    """Shift (dy, dx) such that a(y + dy, x + dx) ~ b(y, x); arrays same shape."""
    a = a - a.mean()
    b = b - b.mean()
    F = np.fft.irfft2(np.fft.rfft2(a) * np.conj(np.fft.rfft2(b)), s=a.shape)
    F = np.fft.fftshift(F)
    cy, cx = np.array(F.shape) // 2
    sub = F[cy - max_px:cy + max_px + 1, cx - max_px:cx + max_px + 1]
    iy, ix = np.unravel_index(sub.argmax(), sub.shape)
    return iy - max_px, ix - max_px, float(sub.max() / (np.median(np.abs(sub)) + 1e-9))


def overture_polys(path):
    import pyarrow.parquet as pq
    from pyproj import Transformer
    from shapely import wkt
    from shapely.ops import transform
    tr = Transformer.from_crs(4326, 32611, always_xy=True).transform
    t = pq.read_table(path, columns=["wkt", "height"]).to_pydict()
    out, hts = [], []
    for s, ht in zip(t["wkt"], t["height"]):
        g = transform(tr, wkt.loads(s))
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            out.append(p)
            hts.append(ht)
    return out, hts


def rasterize(polys, shape, offset, scale=1):
    m = np.zeros(shape, np.uint8)
    r0, c0 = offset
    for p in polys:
        xy = np.asarray(p.exterior.coords)[:, :2]
        px = np.stack([((xy[:, 0] - GX0) / RES - c0) / scale, ((GY1 - xy[:, 1]) / RES - r0) / scale], 1)
        cv2.fillPoly(m, [px.round().astype(np.int32)], 1)
    return m


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/sn2")
    ap.add_argument("--probs", default="/out/sar_vegas/probs")
    ap.add_argument("--collects", default="/out/sar_vegas/collects.json")
    ap.add_argument("--overture", default="/out/sar_vegas/overture_vegas_sar_area.parquet")
    ap.add_argument("--optical", default="/opt/data/aoi_2_vegas_buildings.parquet")
    ap.add_argument("--dem", default="https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N36_00_W116_00_DEM/"
                                     "Copernicus_DSM_COG_10_N36_00_W116_00_DEM.tif")
    ap.add_argument("--out", default="/out/sar_vegas/fused")
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--draws", type=int, default=3)
    args = ap.parse_args()
    sys.path.insert(0, str(Path(args.data) / "code"))
    t_start = time.time()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(args.workers)
    cols = {c["name"]: c for c in json.loads(Path(args.collects).read_text())}
    names = sorted(n for n in cols if (Path(args.probs) / f"{n}.tif").exists())
    cap = [n for n in names if cols[n]["sensor"] == "capella"][0]
    umb = [n for n in names if cols[n]["sensor"] == "umbra"]
    log(len(names), "collects:", cap, "+", len(umb), "Umbra")

    # full grid = union of crops
    crops = {n: json.loads((Path(args.probs) / f"{n}.json").read_text())["crop"] for n in names}
    R1 = max(c[0] + c[2] for c in crops.values())
    C1 = max(c[1] + c[3] for c in crops.values())
    G0 = (min(c[0] for c in crops.values()), min(c[1] for c in crops.values()))
    H, W = R1 - G0[0], C1 - G0[1]
    log("fusion grid", (H, W), "offset", G0)
    dem10 = dem_grid((R1 + 40, C1 + 40), args.dem)
    log("DEM range on grid (m)", float(dem10[G0[0] // 20:R1 // 20, G0[1] // 20:C1 // 20].min()),
        float(dem10[G0[0] // 20:R1 // 20, G0[1] // 20:C1 // 20].max()))

    gt_all, gt_h = overture_polys(args.overture)
    log("Overture polygons", len(gt_all))

    def region_mask(name, cover):
        r0, c0, r1, c1 = ll_box_to_px(REGIONS[name])
        m = np.zeros((H, W), bool)
        m[max(0, r0 - G0[0]):max(0, r1 - G0[0]), max(0, c0 - G0[1]):max(0, c1 - G0[1])] = True
        return m & cover

    # ---- register
    def load_full(n, shift=(0, 0)):
        prob, img, off = read_collect(Path(args.probs) / f"{n}.tif")
        c = cols[n]
        po, h_ref = ortho(prob, off, c, dem10, shift=shift)
        io, _ = ortho(img, off, c, dem10, h_ref=h_ref, shift=shift, interp=cv2.INTER_NEAREST)
        return po, io, off, h_ref

    def place(arr, off):
        """crop array -> slices into the full grid"""
        r, c = off[0] - G0[0], off[1] - G0[1]
        return (slice(r, r + arr.shape[-2]), slice(c, c + arr.shape[-1]))

    def reg_to(a, b, m, coarse=40, fine=6):
        """(dy, dx) in 0.5 m px with a(y + dy, x + dx) ~ b(y, x) over mask m: 2 m search (+-4*coarse px), then
        0.5 m refinement (+-fine px)."""
        ys, xs = np.where(m[::8, ::8])
        y0, y1 = max(0, ys.min() * 8 - 200), min(H, ys.max() * 8 + 208)
        x0, x1 = max(0, xs.min() * 8 - 200), min(W, xs.max() * 8 + 208)
        mm = m[y0:y1, x0:x1].astype(np.float32)
        A, B = a[y0:y1, x0:x1] * mm, b[y0:y1, x0:x1] * mm
        hh, ww = A.shape
        dy, dx, pk = xcorr_shift(cv2.resize(A, (ww // 4, hh // 4), interpolation=cv2.INTER_AREA),
                                 cv2.resize(B, (ww // 4, hh // 4), interpolation=cv2.INTER_AREA), coarse)
        A2 = cv2.warpAffine(A, np.float32([[1, 0, -dx * 4], [0, 1, -dy * 4]]), (ww, hh))
        ry, rx, pk2 = xcorr_shift(A2, B, fine)
        return dy * 4 + ry, dx * 4 + rx, round(pk, 1), round(pk2, 1)

    ov_body = rasterize(gt_all, (H, W), G0).astype(np.float32)
    tune_box = region_mask("tune", np.ones((H, W), bool))
    reg, reg_shift = {}, {}
    # Umbra: DEM orthorectification, then the constant residual against Overture on the TUNE region only
    for n in umb:
        prob, img, off = read_collect(Path(args.probs) / f"{n}.tif")
        po, h_ref = ortho(prob[:1], off, cols[n], dem10)
        io, _ = ortho(img, off, cols[n], dem10, h_ref=h_ref, interp=cv2.INTER_NEAREST)
        a = np.zeros((H, W), np.float32)
        cover = np.zeros((H, W), bool)
        s = place(io, off)
        a[s] = po[0]
        cover[s] = io > 0
        dy, dx, pk, pk2 = reg_to(a, ov_body, tune_box & cover)
        reg_shift[n] = (dy, dx)
        az = math.radians(cols[n]["sat_az"])
        along = (dx * RES) * math.sin(az) - (dy * RES) * math.cos(az)  # metres toward the satellite
        reg[n] = dict(sensor="umbra", h_ref=round(h_ref, 1), residual_shift_m=[float(dy * RES), float(dx * RES)], peak=pk,
                      peak_fine=pk2, along_look_m=round(float(along), 1), sat_az=cols[n]["sat_az"],
                      incidence=cols[n]["incidence"], fit_on="Overture, tune region only")
        log("reg", n[-28:], reg[n])
        del prob, img, po, io, a, cover
    bad = [n for n in umb if reg[n]["peak"] < 2.5]  # no correlation peak: registration failed
    for n in bad:
        reg[n]["excluded"] = "registration failed (no correlation peak); left out of every result"
    umb = [n for n in umb if n not in bad]
    names = [cap] + umb
    log("excluded", bad)
    maps = {}
    for n in umb:
        po, io, off, _ = load_full(n, shift=reg_shift[n])
        maps[n] = (po.astype(np.uint8), io, off)
    log("registered Umbra", len(umb), f"{time.time() - t_start:.0f}s")
    # Capella: terrain-corrected GEO; its residual is fitted against the fused Umbra map (no labels)
    acc = np.zeros((H, W), np.float32)
    wt = np.zeros((H, W), np.float32)
    for n in umb:
        po, io, off = maps[n]
        s = place(io, off)
        acc[s] += po[0] * (io > 0)
        wt[s] += io > 0
    ub = acc / np.maximum(wt, 1)
    cp, ci, coff, _ = load_full(cap)
    a = np.zeros((H, W), np.float32)
    cc = np.zeros((H, W), bool)
    s = place(ci, coff)
    a[s] = cp[0]
    cc[s] = ci > 0
    dy, dx, pk, pk2 = reg_to(a, ub, cc & (wt > 0))
    ody, odx, opk, _ = reg_to(a, ov_body, cc & ~tune_box, coarse=10)  # diagnostic only, never applied
    reg[cap] = dict(sensor="capella", residual_shift_m=[dy * RES, dx * RES], peak=pk, peak_fine=pk2,
                    fit_on="fused Umbra building probability (no labels)",
                    diagnostic_raw_offset_vs_overture_m=[ody * RES, odx * RES])
    log("reg capella", reg[cap])
    reg_shift[cap] = (dy, dx)
    po, io, off, _ = load_full(cap, shift=(dy, dx))
    maps[cap] = (po.astype(np.uint8), io, off)
    del acc, wt, ub, a, cc, ov_body
    (out / "registration.json").write_text(json.dumps(reg, indent=1))
    log("registered", len(maps), f"{time.time() - t_start:.0f}s")

    cover_all = np.ones((H, W), bool)
    cover_any = np.zeros((H, W), bool)
    for n in umb:
        po, io, off = maps[n]
        c = np.zeros((H, W), bool)
        c[place(io, off)] = io > 0
        cover_all &= c
        cover_any |= c
    cap_cover = np.zeros((H, W), bool)
    cap_cover[place(maps[cap][1], maps[cap][2])] = maps[cap][1] > 0
    masks = {"tune": region_mask("tune", cover_all), "R": region_mask("R", cover_all & cap_cover),
             "O": region_mask("O", cap_cover)}
    log("region areas km2", {k: round(v.sum() * RES * RES / 1e6, 2) for k, v in masks.items()})

    def fuse(sel, y0=0, x0=0, y1=None, x1=None):
        """Mean probability (0..1) of the selected collects over full-grid rows y0:y1, cols x0:x1 (no-data excluded)."""
        y1, x1 = y1 or H, x1 or W
        acc = np.zeros((3, y1 - y0, x1 - x0), np.float32)
        wt = np.zeros((y1 - y0, x1 - x0), np.float32)
        for n in sel:
            po, io, off = maps[n]
            r, c = off[0] - G0[0], off[1] - G0[1]
            ya, yb, xa, xb = max(y0, r), min(y1, r + io.shape[0]), max(x0, c), min(x1, c + io.shape[1])
            if ya >= yb or xa >= xb:
                continue
            v = (io[ya - r:yb - r, xa - c:xb - c] > 0).astype(np.float32)
            acc[:, ya - y0:yb - y0, xa - x0:xb - x0] += po[:, ya - r:yb - r, xa - c:xb - c] * v
            wt[ya - y0:yb - y0, xa - x0:xb - x0] += v
        return acc / np.maximum(wt, 1) / 255.0, wt

    boxes = {}
    for k, m in masks.items():
        ys, xs = np.where(m)
        boxes[k] = (ys.min(), xs.min(), ys.max() + 1, xs.max() + 1)
    cache = {}

    def run(sel, region, kw):
        y0, x0, y1, x1 = boxes[region]
        key = (tuple(sorted(sel)), region)
        if key not in cache:
            if len(cache) > 8:
                cache.clear()
            cache[key] = fuse(sel, y0, x0, y1, x1)[0]
        polys = polygonize(cache[key], (G0[0] + y0, G0[1] + x0), kw, pool, mask=masks[region][y0:y1, x0:x1])
        return [p for p, _ in polys], (G0[0] + y0, G0[1] + x0), masks[region][y0:y1, x0:x1]

    # ---- tune watershed thresholds on the tune region (single looks: 6 Umbra collects; fused: all Umbra)
    rng = np.random.default_rng(0)
    tune_single = list(rng.choice(umb, 6, replace=False))
    best = {}
    for kind, sels in (("single", [[n] for n in tune_single]), ("fused", [umb])):
        scores = []
        for kw in PP_GRID:
            tot = np.zeros(3)
            for sel in sels:
                pr, off, m = run(sel, "tune", kw)
                r = score(gt_all, pr, m, off)
                tot += [r["tp"], r["fp"], r["fn"]]
            scores.append(2 * tot[0] / max(2 * tot[0] + tot[1] + tot[2], 1))
            log("tune", kind, kw, round(scores[-1], 4))
        best[kind] = PP_GRID[int(np.argmax(scores))]
        log("best pp", kind, best[kind], round(max(scores), 4))

    res = {"regions_km2": {k: round(v.sum() * RES * RES / 1e6, 2) for k, v in masks.items()}, "postproc": best,
           "tune_single_collects": tune_single, "single_R": {}, "fusion_curve_R": {}, "O": {}}
    # ---- single looks on R
    for n in names:
        pr, off, m = run([n], "R", best["single"])
        res["single_R"][n] = dict(score(gt_all, pr, m, off), sensor=cols[n]["sensor"], incidence=cols[n]["incidence"],
                                  sat_az=cols[n]["sat_az"], date=cols[n]["date"])
        log("single R", n[-28:], res["single_R"][n]["f1"])
    # ---- n-look fusion curve on R (Umbra only; plus all Umbra + Capella)
    for k in (2, 4, 8, 16, 32, len(umb)):
        rs = []
        for d in range(1 if k == len(umb) else args.draws):
            sel = list(rng.choice(umb, k, replace=False))
            pr, off, m = run(sel, "R", best["fused"] if k >= 8 else best["single"])
            rs.append(score(gt_all, pr, m, off))
        res["fusion_curve_R"][k] = dict(f1_mean=round(float(np.mean([r["f1"] for r in rs])), 4), draws=rs)
        log("fusion R", k, res["fusion_curve_R"][k]["f1_mean"])
    pr, off, m = run(umb + [cap], "R", best["fused"])
    res["fusion_curve_R"]["all+capella"] = score(gt_all, pr, m, off)
    log("fusion R all+capella", res["fusion_curve_R"]["all+capella"])

    # ---- region O: Capella single look vs optical footprints vs Umbra fused (where covered)
    pr, off, m = run([cap], "O", best["single"])
    res["O"]["capella_single"] = score(gt_all, pr, m, off)
    if os.path.exists(args.optical):
        import geopandas as gpd
        opt = gpd.read_parquet(args.optical, bbox=(-115.21, 36.12, -115.15, 36.15)).to_crs(CRS).geometry.values
        res["O"]["optical_wv3_2015"] = score(gt_all, list(opt), m, off)
    if masks["O"].any():
        pr, off, m = run(umb, "O", best["fused"])
        res["O"]["umbra_fused_where_covered"] = dict(score(gt_all, pr, m, off),
                                                     note="only the part of O some Umbra collects cover")
    log("O", res["O"])
    (out / "results.json").write_text(json.dumps(res, indent=1))

    # ---- products: fused probability + mean SAR image (GeoTIFF), fused footprints (GeoParquet)
    import geopandas as gpd
    import rasterio
    from rasterio.transform import Affine
    prob, wt = fuse(names)
    _, wt_u = fuse(umb)
    tf = Affine(RES, 0, GX0 + G0[1] * RES, 0, -RES, GY1 - G0[0] * RES)
    meanimg = np.zeros((H, W), np.float32)
    for n in umb:
        po, io, off = maps[n]
        s = place(io, off)
        meanimg[s] += io
    meanimg = np.where(cover_any, meanimg / np.maximum(wt_u, 1), 0)
    prof = dict(driver="GTiff", width=W, height=H, dtype="uint8", crs=CRS, transform=tf, compress="deflate",
                tiled=True, blockxsize=512, blockysize=512, predictor=2)
    with rasterio.open(out / "fused_probs.tif", "w", count=4, **prof) as d:
        d.write((np.clip(prob, 0, 1) * 255).round().astype(np.uint8), [1, 2, 3])
        d.write(np.clip(wt, 0, 255).astype(np.uint8), 4)
    with rasterio.open(out / "umbra_mean_vv.tif", "w", count=1, **prof) as d:
        d.write(np.clip(meanimg, 0, 255).astype(np.uint8), 1)
    with rasterio.open(out / "capella_hh.tif", "w", count=1, **prof) as d:
        a = np.zeros((H, W), np.uint8)
        a[place(maps[cap][1], maps[cap][2])] = maps[cap][1]
        d.write(a, 1)
    polys = polygonize(prob, G0, best["fused"], pool, mask=(wt > 0))
    gdf = gpd.GeoDataFrame({"confidence": np.array([c for _, c in polys], np.float32)},
                           geometry=[p for p, _ in polys], crs=CRS)
    looks = np.array([wt[min(H - 1, int((GY1 - p.centroid.y) / RES) - G0[0]),
                         min(W - 1, int((p.centroid.x - GX0) / RES) - G0[1])] for p, _ in polys])
    gdf["n_looks"] = looks.astype(np.int16)
    gdf["area_m2"] = gdf.area.astype(np.float32).round(1)
    gdf = gdf[gdf.area_m2 >= 20].to_crs(4326)
    gdf = gdf.iloc[np.argsort(gdf.hilbert_distance().values, kind="stable")].reset_index(drop=True)
    gdf.insert(0, "id", [f"vegas-sar-{i:06d}" for i in range(len(gdf))])
    gdf["source"] = f"SAR: Capella {cols[cap]['date']} (HH) + {len(umb)} Umbra collects {min(cols[n]['date'] for n in umb)}.." \
                    f"{max(cols[n]['date'] for n in umb)} (VV)"
    gdf["model"] = "SN6-trained single-pol SAR ConvNeXt-B U-Net (sn6sar_anypol_20k), multi-look fused"
    gdf.to_parquet(out / "vegas_sar_buildings.parquet", compression="zstd", write_covering_bbox=True,
                   schema_version="1.1.0", row_group_size=10000)
    res["product"] = dict(buildings=len(gdf), km2=round(float((wt > 0).sum()) * RES * RES / 1e6, 1),
                          median_looks=float(np.median(looks)) if len(looks) else 0)
    res["wall_minutes"] = round((time.time() - t_start) / 60, 1)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    log("done", res["product"], res["wall_minutes"], "min")


if __name__ == "__main__":
    main()
