"""Score road submissions (CSV: ImageId, WKT_Pix) with our APLS on our test tiles, and compare entries.

Every entry is scored on exactly the same tiles with the same scorer (sn2/apls.py): mean over tiles per city, mean
of cities, bootstrap 95 % CI over tiles within city; differences against --ref are paired.
An entry is name=path, where path is a submission CSV (e.g. albu's skeleton.py output; ImageIds like
"_Vegas_img12", which his released code writes, are mapped back to "AOI_2_Vegas_img12"), or a results.json from
jobs/train_multi.py / jobs/train_road.py (its stored per-tile APLS is used), or "<file>.json::<config>" for a setting
scored by scripts/road_extract_dev.py test.

  python scripts/score_road_csv.py --labels data/sn3/road_labels.json --split results/roads/joint_split.json \
      --entries albu=submission.txt ours=results.json --ref albu --out results/roads/head_to_head.json
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sn2"))
import apls as A  # noqa: E402

NUM = {"Vegas": 2, "Paris": 3, "Shanghai": 4, "Khartoum": 5}
GT = PRED = None


def city(i):
    return next(c for c in A.CITY if i.startswith(c + "_"))


def norm_id(i):
    m = re.match(r"^(?:AOI_\d)?_?(Vegas|Paris|Shanghai|Khartoum)_(img\d+)$", i)
    return f"AOI_{NUM[m.group(1)]}_{m.group(1)}_{m.group(2)}" if m else i


def read_csv(path):
    import pandas as pd
    from shapely import wkt

    out = defaultdict(list)
    for i, w in pd.read_csv(path)[["ImageId", "WKT_Pix"]].values:
        i = norm_id(i)
        out[i]
        g = wkt.loads(w)
        if not g.is_empty:
            out[i].append(list(g.coords))
    return out


def one(i):
    r = A.apls(GT[i], PRED.get(i, []), A.pixel_scale(city(i)))
    return i, None if r is None else r["apls"]


def main():
    global GT, PRED
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--entries", nargs="+", required=True)
    ap.add_argument("--ref", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    GT = json.loads(Path(a.labels).read_text())
    ids = json.loads(Path(a.split).read_text())["road_test"]
    per = {}
    for e in a.entries:
        name, path = e.split("=", 1)
        if ".json" in path:  # results.json, or "<extract_test>.json::<config name>" from scripts/road_extract_dev.py
            path, _, cfg = path.partition("::")
            r = json.loads(Path(path).read_text())
            if cfg:
                per[name] = r["_per_tile"][cfg]
            else:
                r = r.get("roads_eval", r.get("roads", r))
                per[name] = r["sn3"]["per_tile"] if "sn3" in r else r
        else:
            PRED = read_csv(path)
            missing = [i for i in ids if i not in PRED]
            print(name, "tiles in csv:", len(PRED), "test tiles without a row:", len(missing))
            with ProcessPoolExecutor() as ex:
                per[name] = dict(ex.map(one, ids, chunksize=4))
    tiles = [i for i in ids if per[a.ref].get(i) is not None]
    cities = sorted({city(i) for i in tiles})
    idx = {c: np.array([k for k, i in enumerate(tiles) if city(i) == c]) for c in cities}
    rng = np.random.default_rng(0)
    boots = [{c: rng.choice(idx[c], len(idx[c])) for c in cities} for _ in range(5000)]
    ov = lambda v, ix: float(np.mean([v[ix[c]].mean() for c in cities]))
    V = {n: np.array([p[i] for i in tiles], np.float64) for n, p in per.items()}
    ref = np.array([ov(V[a.ref], b) for b in boots])
    out = {"n_tiles": {c: int(len(idx[c])) for c in cities}, "entries": {}}
    for n, v in V.items():
        b = np.array([ov(v, bb) for bb in boots])
        out["entries"][n] = dict(
            apls=round(ov(v, idx), 4), ci95=[round(float(np.percentile(b, q)), 4) for q in (2.5, 97.5)],
            per_city={c: round(float(v[idx[c]].mean()), 4) for c in cities},
            diff_vs_ref=round(ov(v, idx) - ov(V[a.ref], idx), 4),
            diff_ci95=[round(float(np.percentile(b - ref, q)), 4) for q in (2.5, 97.5)],
            zero_tiles=int((v == 0).sum()))
        o = out["entries"][n]
        print(f"{n:28s} {o['apls']:.4f} {o['ci95']} " + " ".join(f"{c[6:9]} {x:.3f}" for c, x in o["per_city"].items())
              + f" | vs {a.ref}: {o['diff_vs_ref']:+.4f} {o['diff_ci95']}")
    out["per_tile"] = {n: {i: per[n][i] for i in tiles} for n in per}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
