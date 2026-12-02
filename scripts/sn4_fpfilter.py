"""SN4 false-positive filter and threshold choice, fitted on the tuning tiles only, applied once to the test tiles.

cannab's 2019 winning solution ended with a LightGBM classifier that scored each predicted building and dropped the
likely false positives. This is the same idea on the per-building dumps of jobs/eval_sn4_ens.py:

  * rows: every predicted building, for every watershed setting in the grid, with its features (sn4_pp.FEATS), the
    tile's look angle, the setting's thresholds and simple tile-level context, and whether it is a true positive;
  * a gradient-boosted classifier P(true positive) is trained on the tuning tiles with 5-fold cross-validation
    grouped by location (all 27 views of a location stay in one fold), giving out-of-fold scores;
  * per look-angle band, the (watershed setting, score threshold) pair with the best out-of-fold F1 is chosen;
  * the classifier refit on all tuning tiles scores the test buildings, and the chosen pairs give the test F1.

Removing a prediction cannot create a new match here: watershed instances do not overlap, so each ground-truth
building has at most one prediction with IoU >= 0.5, and F1 after filtering follows exactly from the kept rows.

  python scripts/sn4_fpfilter.py <dir with inst_tune.npz, inst_test.npz, ens_results.json> <meta.json> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jobs"))
from sn4_pp import FEATS  # noqa: E402

BANDS = ("NADIR", "OFF", "VOFF")


def band_of(ang):
    return "NADIR" if ang <= 25 else ("OFF" if ang < 40 else "VOFF")


def load(path, meta, grid):
    z = np.load(path)
    tids = z["tile_ids"]
    ang = np.array([meta[t]["angle"] for t in tids], np.float32)
    loc = np.array([meta[t]["loc"] for t in tids])
    tile, setting = z["tile"], z["setting"].astype(np.int32)
    f = z["feats"]
    g = np.array([[s["t_mask"], s["t_seed"], s["min_seed"]] for s in grid], np.float32)
    # tile-level context for each (tile, setting): number of buildings, mean building confidence
    key = tile.astype(np.int64) * 1000 + setting
    _, inv, cnt = np.unique(key, return_inverse=True, return_counts=True)
    sum_body = np.bincount(inv, weights=f[:, FEATS.index("body_mean")])
    X = np.column_stack([f, np.log1p(f[:, 0]), ang[tile], g[setting], cnt[inv], (sum_body / cnt)[inv]]).astype(np.float32)
    names = FEATS + ["log_area", "angle", "t_mask", "t_seed", "min_seed", "tile_n", "tile_body_mean"]
    return dict(X=X, names=names, tp=z["tp"].astype(bool), tile=tile, setting=setting, n_gt=z["n_gt"],
                band=np.array([band_of(a) for a in ang]), loc=loc, tids=tids)


def f1_of(tp, n_pred, n_gt):
    return 2 * tp / max(n_pred + n_gt, 1)


def band_curves(d, score, thresholds, n_set):
    """-> {band: array (n_set, n_thr) of F1} keeping rows with score >= thr."""
    out = {}
    for b in BANDS:
        tiles_b = np.where(d["band"] == b)[0]
        n_gt = int(d["n_gt"][tiles_b].sum())
        rows_b = np.isin(d["tile"], tiles_b)
        F = np.zeros((n_set, len(thresholds)))
        for s in range(n_set):
            r = rows_b & (d["setting"] == s)
            sc, tp = score[r], d["tp"][r]
            for k, t in enumerate(thresholds):
                keep = sc >= t
                F[s, k] = f1_of(int(tp[keep].sum()), int(keep.sum()), n_gt)
        out[b] = F
    return out


def main():
    import lightgbm as lgb

    src, meta_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    meta = json.loads(meta_path.read_text())
    res = json.loads((src / "ens_results.json").read_text())
    grid = res["grid"]
    tune, test = load(src / "inst_tune.npz", meta, grid), load(src / "inst_test.npz", meta, grid)
    print(f"tune rows {len(tune['tp']):,} on {len(tune['tids'])} tiles; test rows {len(test['tp']):,} on "
          f"{len(test['tids'])} tiles; {len(grid)} settings")
    params = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_data_in_leaf=200, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=4)
    rounds = 400

    # out-of-fold scores on tune, folds grouped by location
    locs = np.unique(tune["loc"])
    rng = np.random.default_rng(0)
    fold_of_loc = dict(zip(rng.permutation(locs), np.arange(len(locs)) % 5))
    fold = np.array([fold_of_loc[l] for l in tune["loc"]])[tune["tile"]]
    oof = np.zeros(len(fold), np.float32)
    for k in range(min(5, len(locs))):
        tr, va = fold != k, fold == k
        m = lgb.train(params, lgb.Dataset(tune["X"][tr], tune["tp"][tr].astype(np.float32)), rounds)
        oof[va] = m.predict(tune["X"][va])
        print(f"fold {k}: {va.sum():,} rows")

    thr = np.round(np.arange(0.0, 0.81, 0.02), 2)
    n_set = len(grid)
    # baseline: no filter (thr 0), setting per band as chosen on tune
    base_tune = band_curves(tune, np.ones(len(tune["tp"])), [0.0], n_set)
    oof_tune = band_curves(tune, oof, thr, n_set)
    choice = {}
    for b in BANDS:
        s0 = int(np.argmax(base_tune[b][:, 0]))
        s, k = np.unravel_index(np.argmax(oof_tune[b]), oof_tune[b].shape)
        choice[b] = {"baseline_setting": s0, "baseline_tune_f1": round(float(base_tune[b][s0, 0]), 4),
                     "setting": int(s), "thr": float(thr[k]), "oof_tune_f1": round(float(oof_tune[b][s, k]), 4),
                     "pp": grid[s]}
        print(b, choice[b])

    # simple filter for comparison: threshold on mean body probability alone, chosen the same way
    bm = FEATS.index("body_mean")
    thr_b = np.round(np.arange(0.3, 0.96, 0.025), 3)
    simple_tune = band_curves(tune, tune["X"][:, bm], thr_b, n_set)

    final = lgb.train(params, lgb.Dataset(tune["X"], tune["tp"].astype(np.float32)), rounds)
    score_test = final.predict(test["X"])
    base_test = band_curves(test, np.ones(len(test["tp"])), [0.0], n_set)
    test_f = {}
    for name, sc, curves, th in (("gbm", score_test, oof_tune, thr), ("body_mean", test["X"][:, bm], simple_tune, thr_b)):
        tc = band_curves(test, sc, th, n_set)
        per = {}
        for b in BANDS:
            s, k = np.unravel_index(np.argmax(curves[b]), curves[b].shape)
            per[b] = round(float(tc[b][s, k]), 4)
        test_f[name] = {"mean_of_bands_f1": round(float(np.mean(list(per.values()))), 4), **per}
    per = {b: round(float(base_test[b][choice[b]["baseline_setting"], 0]), 4) for b in BANDS}
    test_f["no_filter"] = {"mean_of_bands_f1": round(float(np.mean(list(per.values()))), 4), **per}
    print(json.dumps(test_f, indent=1))

    # how much does the score depend on which locations were drawn? Resample locations with replacement (all 27
    # views of a location move together) and recompute the mean-of-bands F1 with the choices fixed.
    def per_loc_counts(d, score):
        locs = np.unique(d["loc"])
        li = {l: k for k, l in enumerate(locs)}
        C = np.zeros((len(locs), len(BANDS), 3))  # tp, n_pred, n_gt
        for bi, b in enumerate(BANDS):
            c = choice[b]
            keep = (d["setting"] == c["setting"]) & (score >= c["thr"])
            for t in np.where(d["band"] == b)[0]:
                C[li[d["loc"][t]], bi, 2] += d["n_gt"][t]
            rows = np.where(keep & (d["band"][d["tile"]] == b))[0]
            lt = np.array([li[x] for x in d["loc"][d["tile"][rows]]], int)
            np.add.at(C[:, bi, 0], lt, d["tp"][rows])
            np.add.at(C[:, bi, 1], lt, 1)
        return C

    def score_of(C):
        s = C.sum(0)
        return float(np.mean(2 * s[:, 0] / np.maximum(s[:, 1] + s[:, 2], 1)))

    boot = {}
    for name, d, sc in (("test", test, score_test), ("tune_oof", tune, oof)):
        C = per_loc_counts(d, sc)
        r = np.random.default_rng(1)
        bs = np.array([score_of(C[r.integers(0, len(C), len(C))]) for _ in range(2000)])
        boot[name] = {"locations": int(len(C)), "score": round(score_of(C), 4),
                      "p2.5": round(float(np.percentile(bs, 2.5)), 4), "p97.5": round(float(np.percentile(bs, 97.5)), 4),
                      "frac_above_0.730": round(float((bs > 0.730).mean()), 3)}
        C_all = C if name == "test" else np.concatenate([C_all, C])
    boot["tune_oof+test"] = {"locations": int(len(C_all)), "score": round(score_of(C_all), 4)}
    print(json.dumps(boot, indent=1))

    imp = dict(zip(tune["names"], final.feature_importance("gain").round(0).tolist()))
    out = {"choice": choice, "test": test_f, "location_bootstrap": boot,
           "feature_gain": dict(sorted(imp.items(), key=lambda kv: -kv[1])),
           "n_rows": {"tune": int(len(tune["tp"])), "test": int(len(test["tp"]))}, "lgb_params": params,
           "rounds": rounds}
    out_path.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
