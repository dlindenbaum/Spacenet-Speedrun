"""Where does a road model lose APLS? Splits each direction's loss by cause (sn2/apls.py apls_breakdown) and adds
length-based coverage, per city, from a run's road_test_predictions_<ds>.csv.

Causes, GT -> prediction (are real routes reproduced?):
  unsnapped     a GT control point has no predicted road within 4 m  (road missed)
  disconnected  both ends snapped but the predicted graph does not connect them  (broken road / missing link)
  length        connected, but the path is longer or shorter than the real one  (detour / shortcut)
Prediction -> GT (are predicted routes real?): unsnapped = spurious road, disconnected = the prediction links places
the GT does not, length = as above.
Coverage: share of GT length within 4 m of a predicted road (recall) and of predicted length within 4 m of GT
(precision). Border: share of missed GT length lying within 20 m of the tile edge.

  python scripts/road_error_analysis.py --pred data/runs/mt_r3_20k/road_test_predictions_sn3.csv \
      --labels data/sn3/road_labels.json --out results/roads/error_analysis_r3_sn3.json
"""
import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import wkt
from shapely.geometry import LineString, MultiLineString, box
from shapely.ops import unary_union

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sn2"))
from apls import apls_breakdown, pixel_scale  # noqa: E402

CITIES = ["AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai", "AOI_5_Khartoum", "AOI_7_Moscow", "AOI_8_Mumbai"]


def city(i):
    return next(c for c in CITIES if i.startswith(c + "_"))


def one(args):
    i, gt, pr = args
    sx, sy = pixel_scale(city(i))
    r = apls_breakdown(gt, pr, (sx, sy))
    if r is None:
        return i, None
    m = lambda L: MultiLineString([LineString([(x * sx, y * sy) for x, y in l]) for l in L if len(l) > 1])
    G, P = m(gt), m(pr)
    inner = box(20, 20, 1300 * sx - 20, 1300 * sy - 20)
    if P.is_empty:
        r.update(recall=0.0, precision=None, missed_near_border=None)
        return i, r
    Pb, Gb = P.buffer(4.0), G.buffer(4.0)
    missed = G.difference(Pb)
    r.update(recall=1 - missed.length / max(G.length, 1e-9),
             precision=P.intersection(Gb).length / max(P.length, 1e-9),
             missed_len=missed.length, missed_near_border=missed.difference(inner).length)
    return i, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    gt = json.loads(Path(a.labels).read_text())
    pred = defaultdict(list)
    for i, w in pd.read_csv(a.pred)[["ImageId", "WKT_Pix"]].values:
        g = wkt.loads(w)
        pred[i]
        if not g.is_empty:
            pred[i].append(list(g.coords))
    ids = sorted(pred)
    with ProcessPoolExecutor() as ex:
        res = dict(ex.map(one, [(i, gt[i], pred[i]) for i in ids], chunksize=4))
    out = {}
    for c in sorted({city(i) for i in ids}) + ["all"]:
        rs = [r for i, r in res.items() if r is not None and (c == "all" or city(i) == c)]
        if not rs:
            continue
        mean = lambda k: float(np.mean([r[k] for r in rs if r.get(k) is not None]))
        lg = {k: float(np.mean([r["loss_gt"].get(k, 0) for r in rs])) for k in ("unsnapped", "disconnected",
                                                                                 "length", "empty")}
        lp = {k: float(np.mean([r["loss_prop"].get(k, 0) for r in rs])) for k in ("unsnapped", "disconnected",
                                                                                   "length", "empty")}
        ml = sum(r.get("missed_len") or 0 for r in rs)
        out[c] = dict(n_tiles=len(rs), apls=mean("apls"), gt_onto_prop=mean("gt_onto_prop"),
                      prop_onto_gt=mean("prop_onto_gt"), loss_gt_onto_prop=lg, loss_prop_onto_gt=lp,
                      recall_4m=mean("recall"), precision_4m=mean("precision"),
                      missed_length_share_near_border=sum(r.get("missed_near_border") or 0 for r in rs) / max(ml, 1e-9),
                      zero_apls_tiles=sum(r["apls"] == 0 for r in rs))
        print(f"{c:15s} APLS {out[c]['apls']:.3f} | GT->P {out[c]['gt_onto_prop']:.3f} loss "
              + " ".join(f"{k} {v:.3f}" for k, v in lg.items() if v)
              + f" | P->GT {out[c]['prop_onto_gt']:.3f} loss " + " ".join(f"{k} {v:.3f}" for k, v in lp.items() if v)
              + f" | recall {out[c]['recall_4m']:.3f} prec {out[c]['precision_4m']:.3f}"
              f" missed@border {out[c]['missed_length_share_near_border']:.2f} zero {out[c]['zero_apls_tiles']}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"summary": out, "per_tile": {i: {k: v for k, v in r.items()}
                                                                  for i, r in res.items() if r}}, indent=1))


if __name__ == "__main__":
    main()
