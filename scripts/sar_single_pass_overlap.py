"""Radar from one pass vs optical, on the same held-out ground.

Scores the single-pass products (jobs/sar_mv.py product) and the WorldView-3 optical footprints against Overture,
F1 at IoU >= 0.5, buildings >= 20 m^2 on both sides, only inside region O (the WorldView-3 / Capella overlap), only
in held-out TEST cells (the 500 m cells the single-pass model never trained or tuned on), and only where the radar
pass has data (its image > 0, eroded 20 m). Also scores each product on all test cells it covers, and reports
height error for matched buildings with an Overture height.

  python scripts/sar_single_pass_overlap.py --products <dir> --capella_img <capella_hh.tif> \
      --umbra_img <registered umbra tif> --optical <parquet> --overture data/overture/vegas_sar_area.parquet \
      --out results/sar_vegas/single_pass_products.json
"""
import argparse
import hashlib
import json
from functools import lru_cache
from pathlib import Path

import cv2
import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
import rasterio
from shapely import wkt
from shapely.strtree import STRtree

GX0, GY1, RES, CELL, G0 = 659000.0, 4003500.0, 0.5, 1000, (1735, 2986)
O_BOX = (-115.205, 36.1211, -115.1526, 36.1450)  # region O: the WorldView-3 / Capella overlap
UMBRA = "umbra_2025-10-24-18-41-30_UMBRA-10"
CAPELLA = "capella_C09_SP_GEO_HH_20231119132416"


@lru_cache(maxsize=None)
def role_of(cid):
    if int(hashlib.md5(f"{cid}sarvegas".encode()).hexdigest(), 16) % 2 == 1:
        return "test"
    return "tune" if int(hashlib.md5(f"{cid}sarvegas-tune".encode()).hexdigest(), 16) % 4 == 0 else "train"


def rc(x, y):
    return (GY1 - y) / RES, (x - GX0) / RES


def cell(x, y):
    r, c = rc(x, y)
    return int((r - G0[0]) // CELL) * 1000 + int((c - G0[1]) // CELL)


class Cover:
    def __init__(self, tif):
        with rasterio.open(tif) as s:
            a = s.read(1) > 0
            self.r0, self.c0 = int(round((GY1 - s.transform.f) / RES)), int(round((s.transform.c - GX0) / RES))
        self.m = cv2.erode(a.astype(np.uint8), np.ones((81, 81), np.uint8)) > 0

    def __call__(self, x, y):
        r, c = rc(x, y)
        r, c = int(r) - self.r0, int(c) - self.c0
        return 0 <= r < self.m.shape[0] and 0 <= c < self.m.shape[1] and bool(self.m[r, c])


def in_box(x, y, box_utm):
    return box_utm[0] <= x < box_utm[2] and box_utm[1] <= y < box_utm[3]


def select(geoms, keep):
    out = []
    for i, g in enumerate(geoms):
        if g.area < 20:
            continue
        c = g.centroid
        if keep(c.x, c.y):
            out.append(i)
    return out


def match(gt, pred):
    gh, ph = np.full(len(gt), -1), np.zeros(len(pred), bool)
    if not gt or not pred:
        return gh, ph
    tree, pairs = STRtree(gt), []
    for i, p in enumerate(pred):
        for j in tree.query(p):
            inter = p.intersection(gt[j]).area
            if inter > 0:
                iou = inter / (p.area + gt[j].area - inter)
                if iou >= 0.5:
                    pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    for _, i, j in pairs:
        if not ph[i] and gh[j] < 0:
            ph[i], gh[j] = True, i
    return gh, ph


def f1(gh, ph):
    tp, fp, fn = int((gh >= 0).sum()), int((~ph).sum()), int((gh < 0).sum())
    return dict(f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4), precision=round(tp / max(tp + fp, 1), 4),
                recall=round(tp / max(tp + fn, 1), 4), tp=tp, fp=fp, fn=fn)


def main():
    ap = argparse.ArgumentParser()
    for k in ("products", "capella_img", "umbra_img", "optical", "overture", "out"):
        ap.add_argument(f"--{k}", required=True)
    a = ap.parse_args()
    t = pq.read_table(a.overture, columns=["wkt", "height"]).to_pydict()
    ov = gpd.GeoDataFrame({"height": t["height"]}, geometry=[wkt.loads(w) for w in t["wkt"]], crs=4326).to_crs(32611)
    from pyproj import Transformer
    tr = Transformer.from_crs(4326, 32611, always_xy=True)
    (x0, y0), (x1, y1) = tr.transform(O_BOX[0], O_BOX[1]), tr.transform(O_BOX[2], O_BOX[3])
    box = (x0, y0, x1, y1)
    test = lambda x, y: role_of(cell(x, y)) == "test"
    covers = {CAPELLA: Cover(a.capella_img), UMBRA: Cover(a.umbra_img)}
    prod = Path(a.products)
    preds = {f"{CAPELLA}__sar_sp": (CAPELLA, "single-pass model, Capella pass"),
             f"{UMBRA}__sar_sp": (UMBRA, "single-pass model, Umbra pass"),
             f"{UMBRA}__sn6_as_is": (UMBRA, "SpaceNet 6 model as is, Umbra pass")}
    ovg, ovh = list(ov.geometry), ov.height.values
    res = {"protocol": "F1 at IoU >= 0.5 vs Overture, buildings >= 20 m^2, held-out test cells, where the pass has data"}

    def run(geoms, keep, heights=None):
        gi, pi = select(ovg, keep), select(geoms, keep)
        gh, ph = match([ovg[i] for i in gi], [geoms[i] for i in pi])
        r = f1(gh, ph)
        r["overture_buildings"] = len(gi)
        if heights is not None:
            pairs = [(ovh[gi[j]], heights[pi[gh[j]]]) for j in range(len(gi)) if gh[j] >= 0 and ovh[gi[j]] == ovh[gi[j]]
                     and ovh[gi[j]] is not None]
            if pairs:
                g_, p_ = np.array(pairs, float).T
                r["height_mae_m"], r["height_n"] = round(float(np.abs(g_ - p_).mean()), 2), len(pairs)
                r["height_mae_constant_m"] = round(float(np.abs(g_ - np.median(g_)).mean()), 2)
        return r

    for f, (coll, label) in preds.items():
        g = gpd.read_parquet(prod / f"{f}.parquet").to_crs(32611)
        hts = g.height_m.values if "height_m" in g else None
        geoms, cov = list(g.geometry), covers[coll]
        res[f] = {"label": label, "buildings": len(g),
                  "all_test_cells": run(geoms, lambda x, y: test(x, y) and cov(x, y), hts)}
        if coll == CAPELLA:
            res[f]["region_O_test_cells"] = run(geoms, lambda x, y: test(x, y) and cov(x, y) and in_box(x, y, box), hts)
        print(f, json.dumps(res[f]), flush=True)
    opt = gpd.read_parquet(a.optical).to_crs(32611)
    cap = covers[CAPELLA]
    res["optical_wv3_2015"] = {"label": "WorldView-3 optical footprints (SpaceNet 2 model)",
                               "region_O_test_cells": run(list(opt.geometry), lambda x, y: test(x, y) and cap(x, y)
                                                          and in_box(x, y, box))}
    print("optical", json.dumps(res["optical_wv3_2015"]), flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
