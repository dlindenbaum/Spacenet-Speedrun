"""Why are houses missed by the spaceborne SAR model? (README 8d, "Why houses fail")

Inputs (paths relative to the working directory): diag/fused_ft_probs.tif and fused_ft/vegas_sar_buildings.parquet
from jobs/sar_vegas_fuse.py (adapted run), diag/<collect>.tif per-collect maps from jobs/sar_vegas_infer.py, and the
repo's Overture extract, collects and registration files. Houses = Overture buildings < 300 m^2 in held-out residential
test cells. Prints building probability on/near houses, product recall at looser IoU, how many houses each predicted
polygon covers, and for single looks (names as arguments, with --singles) the offset of matched predictions along the
look direction against the expected roof layover h * cot(incidence).
"""
import json, sys, math, hashlib, warnings, numpy as np, cv2, rasterio, geopandas as gpd
warnings.filterwarnings('ignore')
sys.path.insert(0, '/home/user/Spacenet-Speedrun/jobs'); sys.path.insert(0, '/home/user/Spacenet-Speedrun/sn2')
import sar_vegas_fuse as F
from concurrent.futures import ProcessPoolExecutor
from shapely.strtree import STRtree
from shapely import affinity
G0 = (1735, 2986); CELL = 1000
split = lambda cid: int(hashlib.md5(f"{cid}sarvegas".encode()).hexdigest(), 16) % 2
if __name__ == '__main__':
    gt, hts = F.overture_polys('/home/user/Spacenet-Speedrun/data/overture/vegas_sar_area.parquet')
    with rasterio.open('diag/fused_ft_probs.tif') as r:
        fp = r.read(); H, W = fp.shape[1:]
    looks = fp[3]
    reg_band = np.zeros((H, W), bool); r0, c0, r1, c1 = F.ll_box_to_px(F.REGIONS['tune']); reg_band[r0 - G0[0]:r1 - G0[0], max(0, c0 - G0[1]):c1 - G0[1]] = True
    evalm = (looks >= 42) & ~reg_band
    def rc(p):
        c = p.centroid; return int((F.GY1 - c.y) / F.RES) - G0[0], int((c.x - F.GX0) / F.RES) - G0[1]
    items = []
    for g, h in zip(gt, hts):
        if g.area < 20: continue
        r, c = rc(g)
        if 0 <= r < H and 0 <= c < W and evalm[r, c]:
            items.append((g, h, (r // CELL) * 1000 + c // CELL))
    cells = {}
    for g, h, cid in items: cells.setdefault(cid, []).append(g.area)
    resid = {cid for cid, a in cells.items() if len(a) >= 10 and np.median(a) < 300 and split(cid) == 1}
    houses = [(g, h) for g, h, cid in items if cid in resid and g.area < 300]
    large = [(g, h) for g, h, cid in items if split(cid) == 1 and cid not in resid and g.area >= 1000]
    print(f'test residential cells {len(resid)}, houses (<300 m2) {len(houses)}, height known {sum(h is not None for _, h in houses)}, '
          f'median height {np.nanmedian([h if h is not None else np.nan for _, h in houses]):.1f} m, median area {np.median([g.area for g, _ in houses]):.0f} m2')
    # 1) is there building probability on or near the house in the fused map?
    def probe(polys):
        res = []
        for g, _ in polys:
            xy = np.asarray(g.exterior.coords)[:, :2]
            px = np.stack([(xy[:, 0] - F.GX0) / F.RES - G0[1], (F.GY1 - xy[:, 1]) / F.RES - G0[0]], 1)
            x0, y0 = int(px[:, 0].min()) - 31, int(px[:, 1].min()) - 31
            x1, y1 = int(px[:, 0].max()) + 32, int(px[:, 1].max()) + 32
            if x0 < 0 or y0 < 0 or x1 > W or y1 > H: continue
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(m, [(px - [x0, y0]).round().astype(np.int32)], 1)
            win = fp[0][y0:y1, x0:x1] / 255.0
            body = win[m > 0]
            if body.size == 0: continue
            md = cv2.dilate(m, np.ones((61, 61), np.uint8)) > 0
            res.append((body.mean(), body.max(), win[md].max()))
        return np.array(res)
    for name, sel in ([] if '--singles' in sys.argv else (('houses', houses), ('large (>=1000 m2)', large))):
        idx = np.random.default_rng(0).choice(len(sel), min(250, len(sel)), replace=False)
        a = probe([sel[i] for i in idx])
        print(f'fused map, {name} (n={len(idx)}): mean body prob inside {a[:, 0].mean():.2f}; share with max prob inside > 0.5: {(a[:, 1] > 0.5).mean():.2f}; '
              f'any prob > 0.5 within 15 m: {(a[:, 2] > 0.5).mean():.2f}')
    # 2) fused product polygons: recall at looser IoU
    prod = gpd.read_parquet('fused_ft/vegas_sar_buildings.parquet').to_crs(F.CRS).geometry.values
    tree = STRtree(list(prod))
    def best_iou(g):
        best = 0
        for j in tree.query(g):
            p = prod[j]; i = p.intersection(g).area
            if i > 0: best = max(best, i / (p.area + g.area - i))
        return best
    hg0 = [g for g, _ in houses]; htree0 = STRtree(hg0)
    pt = [p for p in prod if len(htree0.query(p, predicate='intersects'))]
    k = np.array([len(htree0.query(p, predicate='intersects')) for p in pt])
    print(f'fused product polygons touching houses: {len(pt)}; houses touched per polygon: median {np.median(k):.0f}, mean {k.mean():.1f}, share touching >= 2 houses {(k >= 2).mean():.2f}; median polygon area {np.median([p.area for p in pt]):.0f} m2', flush=True)
    for name, sel in ([] if '--singles' in sys.argv else (('houses', houses), ('large', large))):
        b = np.array([best_iou(g) for g, _ in sel])
        print(f'fused product, {name}: best-IoU >= 0.5 {(b >= .5).mean():.3f} | >= 0.3 {(b >= .3).mean():.3f} | >= 0.1 {(b >= .1).mean():.3f} | any overlap {(b > 0).mean():.3f}')
    # 3) single looks: offset of matched predictions along the look direction
    cols = {c['name']: c for c in json.load(open('/home/user/Spacenet-Speedrun/results/sar_vegas/collects.json'))}
    reg = json.load(open('/home/user/Spacenet-Speedrun/results/sar_vegas/registration_adapted.json'))
    dem10 = F.dem_grid((26000, 26000), 'https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N36_00_W116_00_DEM/Copernicus_DSM_COG_10_N36_00_W116_00_DEM.tif')
    pool = ProcessPoolExecutor(2)
    hg = [g for g, _ in houses]; hh = np.array([h if h is not None else np.nan for _, h in houses])
    htree = STRtree(hg)
    for n in [a for a in sys.argv[1:] if not a.startswith('--')]:
        c = cols[n]; rg = reg[n]
        prob, img, off = F.read_collect(f'diag/{n}.tif')
        sh = (rg['residual_shift_m'][0] / F.RES, rg['residual_shift_m'][1] / F.RES)
        po, _ = F.ortho(prob, off, c, dem10, h_ref=rg.get('h_ref'), shift=sh)
        io, _ = F.ortho(img, off, c, dem10, h_ref=rg.get('h_ref'), shift=sh, interp=cv2.INTER_NEAREST)
        # restrict to residential test cells
        m = np.zeros(io.shape, bool)
        rr, cc = np.mgrid[0:io.shape[0]:50, 0:io.shape[1]:50]
        for y, x in zip(rr.ravel(), cc.ravel()):
            gr, gc = y + off[0] - G0[0], x + off[1] - G0[1]
            if (gr // CELL) * 1000 + gc // CELL in resid: m[y:y + 50, x:x + 50] = True
        m &= io > 0
        polys = [p for p, _ in F.polygonize(po.astype(np.float32) / 255, off, dict(t_mask=0.3, t_seed=0.8, min_seed=32), pool, mask=m)]
        az = math.radians(c['sat_az']); u = np.array([math.sin(az), math.cos(az)])  # (east, north) toward the satellite
        along, across, ious, hm = [], [], [], []
        for p in polys:
            best, bj = 0, -1
            for j in htree.query(p):
                i = p.intersection(hg[j]).area
                if i > 0:
                    iou = i / (p.area + hg[j].area - i)
                    if iou > best: best, bj = iou, j
            if best >= 0.1:
                d = np.array([p.centroid.x - hg[bj].centroid.x, p.centroid.y - hg[bj].centroid.y])
                along.append(d @ u); across.append(d @ np.array([u[1], -u[0]])); ious.append(best); hm.append(hh[bj])
        along, across, ious = np.array(along), np.array(across), np.array(ious)
        hmed = np.nanmedian(hm) if len(hm) else np.nan
        k1 = np.array([len(htree.query(p, predicate='intersects')) for p in polys if len(htree.query(p, predicate='intersects'))])
        print(f'{n[-30:]}: inc {c["incidence"]:.0f}, houses matched at IoU>=0.1: {len(ious)} of {len(hg)} '
              f'(IoU>=0.5: {(ious >= .5).sum()}); offset toward satellite median {np.median(along):+.1f} m, sideways {np.median(across):+.1f} m; '
              f'expected roof layover for median house height {hmed:.1f} m: {hmed / math.tan(math.radians(c["incidence"])):.1f} m; polygons touching houses {len(k1)}, houses per polygon mean {k1.mean() if len(k1) else 0:.1f}', flush=True)
