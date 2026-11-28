"""Compare the buildings-only, roads-only and joint (buildings + roads) models from jobs/train_multi.py.

Each run directory holds results.json (+ val_predictions.csv for runs scored on buildings). Building F1 is
recomputed per val tile with the SN2 metric; road APLS per test tile comes from results.json. Differences against
the single-task reference are given with a paired bootstrap over tiles, resampled within each city (as
scripts/band_ablation.py), 2,000 draws.

  python scripts/multitask_compare.py --labels data/sn2/labels --out results/roads/multitask_summary.json \
      --runs b=<dir> r=<dir> br=<dir> [br40k=<dir> ...] --ref_b b --ref_r r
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="name=run_dir")
    ap.add_argument("--ref_b", required=True)
    ap.add_argument("--ref_r", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=2000)
    a = ap.parse_args()
    runs = dict(r.split("=", 1) for r in a.runs)
    res = {n: json.loads((Path(d) / "results.json").read_text()) for n, d in runs.items()}
    gt = {}
    for c in AOIS:
        gt.update(load_solution_csv(Path(a.labels) / f"{c}_solutions.csv"))
    rng = np.random.default_rng(0)
    out = {"runs": {}, "buildings": {}, "roads": {}}
    for n, r in res.items():
        out["runs"][n] = {k: r.get(k) for k in ("run", "tasks", "steps", "task_p", "road_w", "wall_minutes")}

    # ---- buildings
    bruns = [n for n in res if "buildings" in res[n]]
    if a.ref_b in bruns:
        val = sorted({i for n in bruns for i in load_solution_csv(Path(runs[n]) / "val_predictions.csv")})
        val = [i for i in val if i in gt]
        idx = {c: np.array([k for k, i in enumerate(val) if i.startswith(c)]) for c in AOIS}
        counts = {}
        for n in bruns:
            pr = load_solution_csv(Path(runs[n]) / "val_predictions.csv")
            counts[n] = np.array([match_tile(gt.get(i, []), pr.get(i, [])) for i in val], np.float64)
        boots = [{c: rng.choice(idx[c], len(idx[c])) for c in AOIS} for _ in range(a.n_boot)]
        ov = lambda cnt, ix: float(np.mean([f1(cnt[ix[c]].sum(0)) for c in AOIS]))
        ref = np.array([ov(counts[a.ref_b], b) for b in boots])
        for n in bruns:
            d = np.array([ov(counts[n], b) for b in boots]) - ref
            out["buildings"][n] = dict(
                overall_f1=round(ov(counts[n], idx), 4),
                per_city={c: round(f1(counts[n][idx[c]].sum(0)), 4) for c in AOIS},
                job_reported_f1=res[n]["buildings"]["overall_f1"],
                pixel_iou=round(res[n]["buildings"].get("building_pixel_iou", float("nan")), 4),
                diff_vs_ref=round(ov(counts[n], idx) - ov(counts[a.ref_b], idx), 4),
                diff_95ci=[round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)])

    # ---- roads
    rruns = [n for n in res if "roads" in res[n]]
    if a.ref_r in rruns:
        tiles = sorted(i for i, v in res[a.ref_r]["roads"]["per_tile"].items() if v is not None)
        idx = {c: np.array([k for k, i in enumerate(tiles) if i.startswith(c)]) for c in AOIS}
        vals = {n: np.array([res[n]["roads"]["per_tile"][i] for i in tiles], np.float64) for n in rruns}
        boots = [{c: rng.choice(idx[c], len(idx[c])) for c in AOIS} for _ in range(a.n_boot)]
        ov = lambda v, ix: float(np.mean([v[ix[c]].mean() for c in AOIS]))
        ref = np.array([ov(vals[a.ref_r], b) for b in boots])
        for n in rruns:
            d = np.array([ov(vals[n], b) for b in boots]) - ref
            rr = res[n]["roads"]
            out["roads"][n] = dict(
                overall_apls=round(ov(vals[n], idx), 4),
                per_city={c: round(float(vals[n][idx[c]].mean()), 4) for c in AOIS},
                pixel_iou=round(rr.get("road_pixel_iou", float("nan")), 4), postproc=rr.get("postproc"),
                diff_vs_ref=round(ov(vals[n], idx) - ov(vals[a.ref_r], idx), 4),
                diff_95ci=[round(float(np.percentile(d, q)), 4) for q in (2.5, 97.5)])
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
