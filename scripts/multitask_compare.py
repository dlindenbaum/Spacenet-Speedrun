"""Cross-table of the shared / single-task models from jobs/train_multi.py, with paired bootstrap CIs.

Each run directory holds results.json (+ val_predictions.csv for runs scored on SN2 buildings).
* SN2 buildings: F1 is recomputed per val tile with the SN2 metric; difference vs --ref_b by a paired bootstrap
  over val tiles, resampled within each city (as scripts/band_ablation.py).
* Roads: APLS per test tile from results.json; difference vs the reference for that test set
  (--ref_r sn3=<name> sn5=<name>), bootstrap over tiles within each city.
* SN4/6/8 buildings: pooled F1 as reported by the job (no per-tile data, so no CI).

  python scripts/multitask_compare.py --labels data/sn2/labels --out results/roads/multitask_summary.json \
      --runs b=<dir> r3=<dir> br=<dir> ... --ref_b b --ref_r sn3=r3 sn5=r5
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sn2.metric import AOIS, load_solution_csv, match_tile  # noqa: E402


def f1(c):
    return 2 * c[0] / max(2 * c[0] + c[1] + c[2], 1)


def ci(d):
    return [round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="name=run_dir")
    ap.add_argument("--ref_b", required=True)
    ap.add_argument("--ref_r", nargs="+", required=True, help="test_set=run name")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    runs = dict(r.split("=", 1) for r in a.runs)
    ref_r = dict(r.split("=", 1) for r in a.ref_r)
    res = {n: json.loads((Path(d) / "results.json").read_text()) for n, d in runs.items()}
    rng = np.random.default_rng(0)
    out = {"runs": {n: {k: r.get(k) for k in ("run", "tasks", "road_train_sets", "extra", "steps", "task_p",
                                               "wall_minutes")} for n, r in res.items()},
           "sn2_buildings": {}, "roads": {}, "xds_buildings": {}}
    for n, r in res.items():  # runs before road_train_sets was recorded: infer it from the in_training flags
        if out["runs"][n]["road_train_sets"] is None and "r" in r["tasks"]:
            out["runs"][n]["road_train_sets"] = [d for d, v in r.get("roads", {}).items() if v.get("in_training")]

    # ---- SN2 buildings
    bruns = [n for n in res if "sn2" in res[n].get("buildings", {})]
    if a.ref_b in bruns:
        gt = {}
        for c in AOIS:
            gt.update(load_solution_csv(Path(a.labels) / f"{c}_solutions.csv"))
        preds = {n: load_solution_csv(Path(runs[n]) / "val_predictions.csv") for n in bruns}
        val = sorted(set(preds[a.ref_b]) & set(gt))
        idx = {c: np.array([k for k, i in enumerate(val) if i.startswith(c)]) for c in AOIS}
        counts = {n: np.array([match_tile(gt.get(i, []), preds[n].get(i, [])) for i in val], np.float64)
                  for n in bruns}
        boots = [{c: rng.choice(idx[c], len(idx[c])) for c in AOIS} for _ in range(a.n_boot)]
        ov = lambda cnt, ix: float(np.mean([f1(cnt[ix[c]].sum(0)) for c in AOIS]))
        ref = np.array([ov(counts[a.ref_b], b) for b in boots])
        for n in bruns:
            rb = res[n]["buildings"]["sn2"]
            out["sn2_buildings"][n] = dict(
                overall_f1=round(ov(counts[n], idx), 4), job_reported_f1=rb["overall_f1"],
                per_city={c: round(f1(counts[n][idx[c]].sum(0)), 4) for c in AOIS},
                pixel_iou=round(rb.get("building_pixel_iou", float("nan")), 4),
                diff_vs_ref=round(ov(counts[n], idx) - ov(counts[a.ref_b], idx), 4),
                diff_95ci=ci(np.array([ov(counts[n], b) for b in boots]) - ref))

    # ---- roads, per test set
    for ds, rname in ref_r.items():
        rruns = [n for n in res if ds in res[n].get("roads", {})]
        if rname not in rruns:
            continue
        tiles = sorted(i for i, v in res[rname]["roads"][ds]["per_tile"].items() if v is not None)
        cities = sorted({next(c for c in res[rname]["roads"][ds]["per_city"] if i.startswith(c + "_")) for i in tiles})
        idx = {c: np.array([k for k, i in enumerate(tiles) if i.startswith(c + "_")]) for c in cities}
        vals = {n: np.array([res[n]["roads"][ds]["per_tile"][i] for i in tiles], np.float64) for n in rruns}
        boots = [{c: rng.choice(idx[c], len(idx[c])) for c in cities} for _ in range(a.n_boot)]
        ov = lambda v, ix: float(np.mean([v[ix[c]].mean() for c in cities]))
        ref = np.array([ov(vals[rname], b) for b in boots])
        out["roads"][ds] = {}
        for n in rruns:
            r = res[n]["roads"][ds]
            out["roads"][ds][n] = dict(
                overall_apls=round(ov(vals[n], idx), 4),
                per_city={c: round(float(vals[n][idx[c]].mean()), 4) for c in cities},
                in_training=r.get("in_training"), postproc=r.get("postproc"),
                postproc_tuned_on=r.get("postproc_tuned_on"), pixel_iou=round(r.get("road_pixel_iou", float("nan")), 4),
                diff_vs_ref=round(ov(vals[n], idx) - ov(vals[rname], idx), 4),
                diff_95ci=ci(np.array([ov(vals[n], b) for b in boots]) - ref))

    # ---- other building datasets
    for n, r in res.items():
        for ds, rx in r.get("buildings", {}).items():
            if ds == "sn2":
                continue
            out["xds_buildings"].setdefault(ds, {})[n] = {k: (v["f1"] if isinstance(v, dict) else v)
                                                          for k, v in rx.items()}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
