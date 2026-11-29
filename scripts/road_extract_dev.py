"""Develop road graph extraction on saved road probabilities (jobs/road_probs.py), on CPU.

  tune  grid-search mask_to_lines settings on the TUNE tiles (APLS, mean over tiles per city, mean of cities),
        printing each setting's score and loss breakdown
  test  score a few named settings once on the TEST tiles, with a paired bootstrap against the first one

  python scripts/road_extract_dev.py tune --probs data/runs/mt_r3_20k/road_probs_native_sn3_road_tune.npz \
      --labels data/sn3/road_labels.json --out results/roads/extract_grid_r3_tune.json
  python scripts/road_extract_dev.py test --probs .../road_probs_native_sn3_road_test.npz --labels ... \
      --configs '{"baseline": {...}, "best": {...}}' --out results/roads/extract_test_r3.json
"""
import argparse
import itertools
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sn2"))
from apls import CITY, apls_breakdown, pixel_scale  # noqa: E402
from roads import mask_to_lines  # noqa: E402

PROBS = GT = None
CHANNEL = 0


def city(i):
    return next(c for c in CITY if i.startswith(c + "_"))


def work(args):
    i, cfgs = args
    p = PROBS[i].astype(np.float32) / 255.0
    ends = p[..., 2] if p.ndim == 3 and p.shape[2] >= 3 else None  # channels: road, junction, end, main (train_road.py)
    p = p[..., CHANNEL] if p.ndim == 3 else p
    out = []
    for kw in cfgs:
        kw = dict(kw)
        if kw.pop("use_ends", False):
            kw["end_prob"] = ends
        r = apls_breakdown(GT[i], mask_to_lines(p, **kw), pixel_scale(city(i)))
        out.append(None if r is None else (r["apls"], r["loss_gt"], r["loss_prop"]))
    return i, out


def summarise(res, k):
    per = defaultdict(list)
    lg, lp = defaultdict(list), defaultdict(list)
    for i, rs in res.items():
        r = rs[k]
        if r is None:
            continue
        per[city(i)].append(r[0])
        for c in ("unsnapped", "disconnected", "length", "empty"):
            lg[c].append(r[1].get(c, 0))
            lp[c].append(r[2].get(c, 0))
    cm = {c: float(np.mean(v)) for c, v in sorted(per.items())}
    return dict(apls=float(np.mean(list(cm.values()))), per_city=cm,
                loss_gt={c: float(np.mean(v)) for c, v in lg.items()},
                loss_prop={c: float(np.mean(v)) for c, v in lp.items()})


def main():
    global PROBS, GT, CHANNEL
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "test"])
    ap.add_argument("--probs", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default="", help="test: JSON {name: mask_to_lines kwargs}")
    ap.add_argument("--grid", default="base", choices=["base", "ends"], help="tune: which settings to search")
    ap.add_argument("--channel", type=int, default=0, help="road channel to extract (3 = main roads, train_road.py --major)")
    a = ap.parse_args()
    PROBS = dict(np.load(a.probs))
    CHANNEL = a.channel
    GT = json.loads(Path(a.labels).read_text())
    ids = sorted(PROBS)
    if a.mode == "tune" and a.grid == "ends":  # road-end-aware extraction (needs the end channel)
        grid = [dict(thr=t, spur_px=10) for t in (0.3, 0.4)]
        for thr in (0.3, 0.4):
            for et in (0.2, 0.4):
                for su in (40, 80, 140):
                    for bp, bmin in [(0, 0), (60, 0.05), (60, 0.15), (120, 0.1)]:
                        grid.append(dict(thr=thr, spur_px=10, use_ends=True, end_thr=et, spur_unconf_px=su,
                                         bridge_px=bp, bridge_p=bmin))
        names = [json.dumps(g) for g in grid]
    elif a.mode == "tune":
        base = dict(thr=0.3, spur_px=10, bridge_px=0)
        grid = [dict(base)]
        for thr, hi in [(0.3, None), (0.2, None), (0.15, 0.5), (0.2, 0.5), (0.1, 0.5), (0.15, 0.7)]:
            for bp, bmin in [(0, 0), (40, 0.1), (60, 0.1), (60, 0.15), (100, 0.1)]:
                for spur in (10, 25):
                    for border in (0, 30):
                        grid.append(dict(thr=thr, thr_hi=hi, spur_px=spur, bridge_px=bp, bridge_p=bmin,
                                         border_px=border))
        names = [json.dumps(g) for g in grid]
    else:
        cfg = json.loads(a.configs)
        names, grid = list(cfg), list(cfg.values())
    with ProcessPoolExecutor() as ex:
        res = dict(ex.map(work, [(i, grid) for i in ids], chunksize=2))
    out = {n: summarise(res, k) for k, n in enumerate(names)}
    order = sorted(out, key=lambda n: -out[n]["apls"])
    for n in order[:15] if a.mode == "tune" else names:
        o = out[n]
        print(f"{o['apls']:.4f} " + " ".join(f"{c[6:9]} {v:.3f}" for c, v in o["per_city"].items())
              + f" | GT->P loss miss {o['loss_gt']['unsnapped']:.3f} broken {o['loss_gt']['disconnected']:.3f}"
              f" len {o['loss_gt']['length']:.3f} | P->GT spur {o['loss_prop']['unsnapped']:.3f}"
              f" link {o['loss_prop']['disconnected']:.3f} | {n}")
    if a.mode == "tune":
        print("baseline (job setting):", round(out[names[0]]["apls"], 4))
    else:  # paired bootstrap vs the first config, tiles resampled within city
        tiles = [i for i in ids if res[i][0] is not None]
        cities = sorted({city(i) for i in tiles})
        idx = {c: np.array([k for k, i in enumerate(tiles) if city(i) == c]) for c in cities}
        v = np.array([[res[i][k][0] for i in tiles] for k in range(len(names))])
        rng = np.random.default_rng(0)
        boots = [{c: rng.choice(idx[c], len(idx[c])) for c in cities} for _ in range(2000)]
        ov = lambda row, ix: float(np.mean([row[ix[c]].mean() for c in cities]))
        for k, n in enumerate(names):
            d = np.array([ov(v[k], b) - ov(v[0], b) for b in boots])
            out[n]["diff_vs_first"] = round(ov(v[k], idx) - ov(v[0], idx), 4)
            out[n]["diff_95ci"] = [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)]
            print(n, out[n]["diff_vs_first"], out[n]["diff_95ci"])
        out["_configs"] = dict(zip(names, grid))
        out["_per_tile"] = {n: {i: res[i][k][0] for i in tiles} for k, n in enumerate(names)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
