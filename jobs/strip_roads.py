# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "torchvision", "timm>=1.0.9", "segmentation-models-pytorch>=0.4", "opencv-python-headless",
#   "shapely>=2", "scikit-image", "scipy", "networkx", "numpy", "pandas", "rasterio", "geopandas>=1.0", "pyproj",
#   "pyarrow>=15", "pillow",
# ]
# ///
"""HF Job (GPU): the road network of an entire WorldView-3 strip -> one GeoParquet of road centre-lines.

System: the validated SN3 entry with APLS 0.661 on our test tiles (section 13b): five road models averaged
(mt_r3_20k, rn_1024, rn_1024_kp, rn_512_kp, rn_s15_kp; the road-end channel averaged over the three with one), then
road-end-aware graph extraction with the setting tuned on the tune tiles. The strip is pixel-identical to the
SpaceNet chips and gets the same per-city stretch, so inputs match training.

Seamless tiling: 1300 px windows on an 1100 px core grid (100 px = 30 m margin). Each window's graph is clipped to its
core; line ends that sit on a core boundary are snapped to their neighbour's within 2.5 m, so roads continue across
window edges. Output (EPSG:4326): one row per road edge with length_m. A downsampled road-probability overview
(uint8 PNG, 1/8 resolution) is saved for figures.
"""
import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import rasterio
import rasterio.errors
import torch
from rasterio.windows import Window

CORE, MARGIN = 1100, 100
WIN = CORE + 2 * MARGIN
OV = 8  # overview downsampling
R = None
CFG = None
CFG_MAIN = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def clip(lines, core):
    from shapely.geometry import LineString

    out = []
    for ln in lines:
        if len(ln) < 2:
            continue
        g = LineString(ln).intersection(core)
        for part in getattr(g, "geoms", [g]):
            if part.geom_type == "LineString" and part.length > 0.5:
                out.append(np.asarray(part.coords, np.float64))
    return out


def extract(args):
    """(road, end, main-road probabilities as uint8, core box) -> (all-road lines, main-road lines) in window px,
    clipped to the core. Main roads use plain extraction (CFG_MAIN); main is None for models without that output."""
    from shapely.geometry import box

    road, end, main, x_hi, y_hi = args
    core = box(MARGIN, MARGIN, x_hi, y_hi)
    lines = R.mask_to_lines(road.astype(np.float32) / 255, end_prob=end.astype(np.float32) / 255, **CFG)
    mlines = R.mask_to_lines(main.astype(np.float32) / 255, **CFG_MAIN) if main is not None else []
    return clip(lines, core), clip(mlines, core)


def snap_boundaries(lines, tol_px=8.3):
    """Snap line ends lying on a core boundary to the mean of nearby ends from the other side."""
    from scipy.spatial import cKDTree

    ends = []
    for k, ln in enumerate(lines):
        for j in (0, -1):
            x, y = ln[j]
            if min(abs(x % CORE), abs(CORE - x % CORE), abs(y % CORE), abs(CORE - y % CORE)) < 1.5:
                ends.append((k, j, x, y))
    if not ends:
        return lines, 0
    P = np.array([(e[2], e[3]) for e in ends])
    tree = cKDTree(P)
    parent = list(range(len(P)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j in tree.query_pairs(tol_px):
        parent[find(i)] = find(j)
    groups = {}
    for i in range(len(P)):
        groups.setdefault(find(i), []).append(i)
    n = 0
    for g in groups.values():
        if len(g) < 2:
            continue
        m = P[g].mean(0)
        for i in g:
            k, j = ends[i][0], ends[i][1]
            lines[k][j] = m
        n += 1
    return lines, n


def main():
    global R, CFG, CFG_MAIN
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/sn2")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--aoi", default="AOI_2_Vegas")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int, default=0, help="debug: only N windows from the middle of the strip")
    ap.add_argument("--price_per_h", type=float, default=2.5)
    ap.add_argument("--members", default="mt_r3_20k:multi:4:1.5,rn_1024:road:1:1.0,rn_1024_kp:road:3:1.0,"
                    "rn_512_kp:road:3:1.0,rn_s15_kp:road:3:1.5", help="run:kind:classes:scale, comma separated")
    ap.add_argument("--cfg", default="strip_roads_cfg.json", help="all-road extraction setting (in code/)")
    ap.add_argument("--cfg_main", default="", help="main-road extraction setting (in code/); needs 4-class members")
    ap.add_argument("--tag", default="", help="output name suffix")
    a = ap.parse_args()
    t_start = time.time()
    root = Path(a.data)
    sys.path.insert(0, str(root / "code"))
    import roads as _R
    import strip_eval as SE
    import train_multi as TM
    import train_road as TR
    import segmentation_models_pytorch as smp

    R = _R
    CFG = json.loads((root / "code" / a.cfg).read_text())
    CFG_MAIN = json.loads((root / "code" / a.cfg_main).read_text()) if a.cfg_main else None
    stretch = np.array(json.loads((root / "stretch.json").read_text())[a.aoi], np.float32)
    enc = "tu-convnext_base.fb_in22k_ft_in1k"
    members = []  # (model, kind, scale, has_kp)
    for item in a.members.split(","):
        run, kind, classes, scale = item.split(":")
        classes, scale = int(classes), float(scale)
        m = smp.Unet(encoder_name=enc, encoder_weights=None, classes=classes)
        m.load_state_dict(torch.load(Path(a.out) / run / "model.pt", map_location="cpu"))
        members.append((m.cuda().to(memory_format=torch.channels_last).eval(), kind, scale, classes))
    log("loaded", len(members), "models")

    def ensemble(img):
        roads_, ends, mains = [], [], []
        for m, kind, scale, ncls in members:
            if kind == "multi":
                p = TM.predict(m, img)[3].astype(np.float32)
                roads_.append(cv2.resize(p, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_AREA))
            else:
                p = TR.predict(m, img, scale).astype(np.float32) / 255
                roads_.append(p[..., 0])
                if ncls >= 3:
                    ends.append(p[..., 2])
                if ncls >= 4:
                    mains.append(p[..., 3])
        to8 = lambda x: (np.clip(np.mean(x, 0), 0, 1) * 255).round().astype(np.uint8)
        return to8(roads_), to8(ends), (to8(mains) if mains and CFG_MAIN else None)

    vrt = SE.mosaic_vrt(a.aoi, f"/tmp/{a.aoi}.vrt")
    lines, mlines, n_win, n_skip, t_read, t_gpu = [], [], 0, 0, 0.0, 0.0
    with rasterio.Env(**SE.ENV), rasterio.open(vrt) as src:
        H, W = src.height, src.width
        tr0 = src.transform
        overview = np.zeros((H // OV + 1, W // OV + 1), np.uint8)
        cores = [(r, c) for r in range(0, H, CORE) for c in range(0, W, CORE)]
        if a.limit:
            cores = cores[len(cores) // 2: len(cores) // 2 + a.limit]
        log(f"mosaic {W} x {H} px, {len(cores)} windows")

        def read(rc):
            r, c = rc
            t = time.time()
            for k in range(6):  # transient S3 read errors happen over a 70-minute run; retry with backoff
                try:
                    with rasterio.Env(**SE.ENV), rasterio.open(vrt) as s:
                        arr = s.read(window=Window(c - MARGIN, r - MARGIN, WIN, WIN), boundless=True, fill_value=0)
                    break
                except rasterio.errors.RasterioIOError:
                    if k == 5:
                        raise
                    log("read retry", rc, k + 1)
                    time.sleep(5 * (k + 1))
            return rc, arr, time.time() - t

        pool = ProcessPoolExecutor(a.workers)
        pending = []

        def drain(block):
            while pending and (block or pending[0][1].done()):
                (r, c), f = pending.pop(0)
                la, lm = f.result()
                for dst, src_ in ((lines, la), (mlines, lm)):
                    for ln in src_:
                        ln[:, 0] += c - MARGIN
                        ln[:, 1] += r - MARGIN
                        dst.append(ln)

        with ThreadPoolExecutor(8) as rex:
            for i in range(0, len(cores), 16):
                for (r, c), arr, dt in rex.map(read, cores[i:i + 16]):
                    t_read += dt
                    z = arr.sum(0) == 0
                    if (~z[MARGIN:MARGIN + CORE, MARGIN:MARGIN + CORE]).mean() < 0.005:
                        n_skip += 1
                        continue
                    x = (arr.astype(np.float32) - stretch[:, :1, None]) / (stretch[:, 1:, None] - stretch[:, :1, None])
                    img = (np.clip(x, 0, 1) * 254 + 1).astype(np.uint8)
                    img[:, z] = 0
                    t = time.time()
                    road, end, main = ensemble(np.ascontiguousarray(img.transpose(1, 2, 0)))
                    road[z] = 0
                    if main is not None:
                        main[z] = 0
                    t_gpu += time.time() - t
                    ch, cw = min(CORE, H - r), min(CORE, W - c)
                    ov = cv2.resize(road[MARGIN:MARGIN + ch, MARGIN:MARGIN + cw], (max(cw // OV, 1), max(ch // OV, 1)),
                                    interpolation=cv2.INTER_AREA)
                    overview[r // OV: r // OV + ov.shape[0], c // OV: c // OV + ov.shape[1]] = ov
                    pending.append(((r, c), pool.submit(extract, (road, end, main, MARGIN + cw, MARGIN + ch))))
                    n_win += 1
                drain(len(pending) > 3 * a.workers)
                if (i // 16) % 10 == 0:
                    log(f"{min(i + 16, len(cores))}/{len(cores)} windows ({n_win} with imagery), {len(lines)} lines, "
                        f"read {t_read:.0f}s gpu {t_gpu:.0f}s wall {time.time() - t_start:.0f}s")
        drain(True)
        pool.shutdown()
    log(f"inference done: {len(lines)} lines from {n_win} windows ({n_skip} empty)")

    import geopandas as gpd
    from shapely.geometry import LineString

    out = Path(a.out) / "strip_roads"
    out.mkdir(parents=True, exist_ok=True)
    model_desc = f"road ensemble {a.members} + road-end-aware extraction"

    def write(ls, name):
        ls, n_snap = snap_boundaries(ls)
        geoms = [LineString(np.c_[ln[:, 0] * tr0.a + tr0.c, ln[:, 1] * tr0.e + tr0.f]) for ln in ls if len(ln) >= 2]
        gdf = gpd.GeoDataFrame(geometry=geoms, crs="EPSG:4326")
        utm = gdf.estimate_utm_crs()
        gdf["length_m"] = gdf.to_crs(utm).length.round(1).astype(np.float32)
        gdf = gdf[gdf.length_m > 0.5]
        gdf = gdf.iloc[np.argsort(gdf.hilbert_distance().values, kind="stable")].reset_index(drop=True)
        gdf.insert(0, "id", [f"{a.aoi.lower()}-{name}-{i:06d}" for i in range(len(gdf))])
        gdf["model"] = model_desc
        f = out / f"{a.aoi.lower()}_{name}{a.tag}.parquet"
        gdf.to_parquet(f, compression="zstd", write_covering_bbox=True, schema_version="1.1.0", row_group_size=20000)
        return dict(segments=len(gdf), km=round(float(gdf.length_m.sum()) / 1000, 1), boundary_snaps=n_snap)

    from shapely.geometry import LineString
    res_all = write(lines, "roads")
    res_main = write(mlines, "main_roads") if CFG_MAIN else None
    cv2.imwrite(str(out / f"{a.aoi.lower()}_road_prob_1_{OV}{a.tag}.png"), overview)
    wall = time.time() - t_start
    stats = dict(aoi=a.aoi, members=a.members, roads=res_all, main_roads=res_main, windows=n_win,
                 empty_windows_skipped=n_skip, mosaic_px=[W, H],
                 transform=[tr0.c, tr0.a, tr0.f, tr0.e], extraction=CFG, extraction_main=CFG_MAIN,
                 time_s=dict(read_io_sum=round(t_read), gpu_sum=round(t_gpu), wall=round(wall)),
                 compute_cost_usd=round(wall / 3600 * a.price_per_h, 2))
    (out / f"{a.aoi.lower()}_roads{a.tag}.stats.json").write_text(json.dumps(stats, indent=1))
    log(json.dumps(stats))


if __name__ == "__main__":
    main()
