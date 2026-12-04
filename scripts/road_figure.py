"""Qualitative road figure: one test tile per city (SN3 + SN5), ground-truth centre-lines vs a model's predicted graph.

Images are read straight from the public SpaceNet bucket and shown with a per-tile 1-99 % stretch; predictions come
from a run's road_test_predictions_<ds>.csv (jobs/train_multi.py). Tiles are picked at the median APLS of the run
in each city, so the figure is typical rather than best-case.

  python scripts/road_figure.py --run_dir data/runs/mt_all_40k --labels_sn3 <road_labels.json> \
      --labels_sn5 <road_labels.json> --out results/roads/qualitative_roads.jpg
"""
import argparse
import io
import json
import re
import urllib.request
from pathlib import Path

import cv2
import numpy as np

BUCKET = "https://spacenet-dataset.s3.amazonaws.com"
CITIES = [("sn3", "AOI_2_Vegas"), ("sn3", "AOI_3_Paris"), ("sn3", "AOI_4_Shanghai"), ("sn3", "AOI_5_Khartoum"),
          ("sn5", "AOI_7_Moscow"), ("sn5", "AOI_8_Mumbai")]


def tile_url(ds, i):
    a, n = re.match(r"(AOI_\d+_\w+?)_((?:img|chip)\d+)$", i).groups()
    if ds == "sn3":
        return f"{BUCKET}/spacenet/SN3_roads/train/{a}/PS-RGB/SN3_roads_train_{a}_PS-RGB_{n}.tif"
    return f"{BUCKET}/spacenet/SN5_roads/train/{a}/PS-RGB/SN5_roads_train_{a}_PS-RGB_{n}.tif"


def read_rgb(url):
    import rasterio

    with rasterio.MemoryFile(urllib.request.urlopen(url, timeout=120).read()) as m, m.open() as r:
        x = r.read().astype(np.float32)
    lo = np.percentile(x.reshape(3, -1), 1, axis=1)[:, None, None]
    hi = np.percentile(x.reshape(3, -1), 99, axis=1)[:, None, None]
    return (np.clip((x - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0)


def read_pred_csv(p):
    import pandas as pd
    from shapely import wkt

    out = {}
    for i, w in zip(*pd.read_csv(p)[["ImageId", "WKT_Pix"]].values.T):
        out.setdefault(i, [])
        g = wkt.loads(w)
        if not g.is_empty:
            out[i].append(list(g.coords))
    return out


def draw(img, lines, color, w):
    for ln in lines:
        pts = (np.asarray(ln)[:, :2] * 4).round().astype(np.int32)
        cv2.polylines(img, [pts], False, color, w, cv2.LINE_AA, shift=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--labels_sn3", required=True)
    ap.add_argument("--labels_sn5", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=520)
    a = ap.parse_args()
    res = json.loads((Path(a.run_dir) / "results.json").read_text())
    gts = {"sn3": json.loads(Path(a.labels_sn3).read_text()), "sn5": json.loads(Path(a.labels_sn5).read_text())}
    preds = {ds: read_pred_csv(Path(a.run_dir) / f"road_test_predictions_{ds}.csv") for ds in gts}
    panels = []
    for ds, city in CITIES:
        pt = {i: v for i, v in res["roads"][ds]["per_tile"].items() if v is not None and i.startswith(city + "_")}
        i = sorted(pt, key=pt.get)[len(pt) // 2]
        im = cv2.cvtColor(read_rgb(tile_url(ds, i)), cv2.COLOR_RGB2BGR)
        im = (im * 0.75).astype(np.uint8)
        draw(im, gts[ds][i], (80, 255, 80), 9)  # ground truth: wide green
        draw(im, preds[ds].get(i, []), (40, 40, 255), 3)  # prediction: thin red
        im = cv2.resize(im, (a.size, a.size), interpolation=cv2.INTER_AREA)
        label = f"{city.split('_', 2)[2].replace('_', ' ')}  APLS {pt[i]:.2f}"
        cv2.rectangle(im, (0, 0), (a.size, 30), (0, 0, 0), -1)
        cv2.putText(im, label, (8, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        panels.append(im)
    grid = np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(a.out, grid, [cv2.IMWRITE_JPEG_QUALITY, 85])
    print("wrote", a.out, grid.shape)


if __name__ == "__main__":
    main()
