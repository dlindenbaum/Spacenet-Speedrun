"""Assets for the roads story page (story/roads/index.html): a handful of real test tiles with every road layer.

For each chosen tile: the 0.3 m image (JPEG, read from the public SpaceNet bucket), ground-truth centre-lines, our
graphs (single model, 5-model ensemble with plain and with road-end-aware extraction), albu's 2018 graph, the shared
model's roads, the road-end probability map (PNG with alpha), and for the split chapter the SN2 chips, building
labels and the shared model's buildings. SN5 tiles carry the SN3-only, SN5-only and shared models' graphs.
Tiles are picked from the results, not by eye: medians per city, and the largest / smallest differences.

  python scripts/build_road_story.py data/road_story
"""
import json
import re
import sys
import urllib.request
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from shapely import wkt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sn2"))
sys.path.insert(0, str(ROOT))
import roads as R  # noqa: E402
from sn2.metric import load_solution_csv  # noqa: E402

B = "https://spacenet-dataset.s3.amazonaws.com/spacenet"
NUM = {"Vegas": 2, "Paris": 3, "Shanghai": 4, "Khartoum": 5}
CITY = lambda i: re.match(r"AOI_\d_([A-Za-z]+)", i).group(1)


def tile_url(i):
    a, n = re.match(r"(AOI_\d+_\w+?)_((?:img|chip)\d+)$", i).groups()
    ds = "SN5_roads" if "chip" in n else "SN3_roads"
    return f"{B}/{ds}/train/{a}/PS-RGB/{ds}_train_{a}_PS-RGB_{n}.tif"


def read_rgb(i):
    import rasterio

    with rasterio.MemoryFile(urllib.request.urlopen(tile_url(i), timeout=180).read()) as m, m.open() as r:
        x = r.read().astype(np.float32)
    v = x.reshape(3, -1)
    v = v[:, v.sum(0) > 0] if (v.sum(0) > 0).any() else v
    lo, hi = np.percentile(v, 1, axis=1)[:, None, None], np.percentile(v, 99, axis=1)[:, None, None]
    return (np.clip((x - lo) / np.maximum(hi - lo, 1), 0, 1) * 255).astype(np.uint8).transpose(1, 2, 0)


def read_lines(path, norm=False):
    out = defaultdict(list)
    for i, w in pd.read_csv(path)[["ImageId", "WKT_Pix"]].values:
        if norm:
            m = re.match(r"^_?(Vegas|Paris|Shanghai|Khartoum)_(img\d+)$", i)
            i = f"AOI_{NUM[m.group(1)]}_{m.group(1)}_{m.group(2)}" if m else i
        out[i]
        g = wkt.loads(w)
        if not g.is_empty:
            out[i].append(list(g.coords))
    return out


rnd = lambda L: [[[round(x, 1), round(y, 1)] for x, y in ln] for ln in L]


def main():
    out = Path(sys.argv[1])
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    (out / "ends").mkdir(exist_ok=True)
    runs = ROOT / "data" / "runs"
    gt3 = json.loads((ROOT / "data/sn3/road_labels.json").read_text())
    gt5 = json.loads((ROOT / "data/sn5/road_labels.json").read_text())
    split = json.loads((ROOT / "results/roads/joint_split.json").read_text())
    h2h = json.loads((ROOT / "results/roads/head_to_head.json").read_text())["per_tile"]
    K = {"albu": "albu 2018 (4-fold ensemble, his code)", "single": "single ConvNeXt-B, plain (sec. 13)",
         "plain": "ensemble x5, plain", "final": "ensemble x5, end-aware"}
    pt = {k: h2h[v] for k, v in K.items()}
    ens_cfg = json.loads((ROOT / "results/roads/extract_test_ends_ens5.json").read_text())["_configs"]
    cfg_plain, cfg_final = ens_cfg["ensemble, plain (best plain on tune)"], dict(ens_cfg["ensemble, end-aware (best on tune)"])
    cfg_final.pop("use_ends", None)
    probs = np.load(runs / "ens5/probs_sn3_road_test.npz")
    L = {"single": read_lines(runs / "mt_r3_20k/road_test_predictions_sn3.csv"),
         "shared": read_lines(runs / "mt_all_40k/road_test_predictions_sn3.csv"),
         "albu": read_lines(ROOT / "results/roads/albu/albu_submission_our_test.csv", norm=True)}
    L5 = {"sn3only": read_lines(runs / "mt_r3_20k/road_test_predictions_sn5.csv"),
          "sn5only": read_lines(runs / "mt_r5_20k/road_test_predictions_sn5.csv"),
          "shared": read_lines(runs / "mt_all_40k/road_test_predictions_sn5.csv")}
    res5 = {k: json.loads((ROOT / f"results/roads/runs/{r}.json").read_text())["roads"]["sn5"]["per_tile"]
            for k, r in (("sn3only", "mt_r3_20k"), ("sn5only", "mt_r5_20k"), ("shared", "mt_all_40k"))}
    bgt = {}
    for a in ("AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai", "AOI_5_Khartoum"):
        bgt.update(load_solution_csv(ROOT / "data/sn2/labels" / f"{a}_solutions.csv"))
    bpred = load_solution_csv(runs / "mt_all_40k/val_predictions.csv")
    val, train, tune = set(split["building_val"]), set(split["building_train"]), set(split["building_tune"])

    # ---- choose tiles from the results
    ids = [i for i in pt["final"] if len(gt3[i]) >= 6]
    pick, roles = [], {}

    def add(i, role):
        roles.setdefault(i, []).append(role)
        if i not in pick:
            pick.append(i)

    for c in NUM:  # the median tile of each city by the final entry
        t = sorted([i for i in ids if CITY(i) == c], key=lambda i: pt["final"][i])
        add(t[len(t) // 2], f"median:{c}")
    full = [i for i in ids if CITY(i) == "Vegas" and all(all(r) for r in split["quads"][i])
            and sum(c in val for r in split["quads"][i] for c in r) >= 1 and 0.75 < pt["final"][i] < 0.95]
    add(sorted(full, key=lambda i: -sum(len(bgt.get(c, [])) for r in split["quads"][i] for c in r))[len(full) // 3], "split")
    gain = sorted(ids, key=lambda i: pt["final"][i] - pt["plain"][i])
    add(next(i for i in reversed(gain) if pt["plain"][i] > 0.3), "ends")
    d = sorted(ids, key=lambda i: pt["final"][i] - pt["albu"][i])
    add(next(i for i in d[int(0.9 * len(d)):] if CITY(i) in ("Khartoum", "Shanghai") and pt["albu"][i] > 0.3), "ours_ahead")
    add(next(i for i in d[int(0.1 * len(d))::-1] if CITY(i) == "Paris" and pt["final"][i] > 0.3), "albu_ahead")
    pick5 = []
    for c in ("Moscow", "Mumbai"):
        t = sorted([i for i, v in res5["shared"].items() if v is not None and c in i and len(gt5[i]) >= 6
                    and (res5["sn3only"].get(i) or 0) < 0.1], key=lambda i: res5["shared"][i])
        pick5.append(t[len(t) // 2])
        roles[pick5[-1]] = [f"transfer:{c}"]

    data = {"tiles": {}, "order": pick + pick5}
    for i in pick:
        img = read_rgb(i)
        cv2.imwrite(str(out / "tiles" / f"{i}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        p = probs[i].astype(np.float32) / 255.0
        e = probs[i][..., 2]
        rgba = np.zeros((650, 650, 4), np.uint8)
        es = cv2.resize(e, (650, 650), interpolation=cv2.INTER_AREA)
        rgba[..., 0], rgba[..., 1], rgba[..., 2] = 255, 122, 182
        rgba[..., 3] = np.clip(es.astype(np.float32) * 3.0, 0, 255).astype(np.uint8)
        cv2.imwrite(str(out / "ends" / f"{i}.png"), cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA))
        quads, chips, bl, bp = split["quads"][i], [], [], []
        for r in (0, 1):
            for c in (0, 1):
                ch = quads[r][c]
                st = "none" if not ch else "val" if ch in val else "train" if ch in train else "tune" if ch in tune else "held"
                chips.append({"r": r, "c": c, "id": ch, "split": st})
                if not ch:
                    continue
                off = lambda poly: [[round(x + 650 * c, 1), round(y + 650 * r, 1)] for x, y in poly.exterior.coords]
                bl += [off(g) for g in bgt.get(ch, [])]
                bp += [off(g) for g in bpred.get(ch, [])] if ch in val else []
        data["tiles"][i] = dict(
            ds="sn3", city=CITY(i), roles=roles[i], size=1300,
            apls={k: round(pt[k][i], 3) for k in pt},
            lines=dict(gt=rnd(gt3[i]), single=rnd(L["single"].get(i, [])), albu=rnd(L["albu"].get(i, [])),
                       shared=rnd(L["shared"].get(i, [])), plain=rnd(R.mask_to_lines(p[..., 0], **cfg_plain)),
                       final=rnd(R.mask_to_lines(p[..., 0], end_prob=p[..., 2], **cfg_final))),
            chips=chips, bgt=bl, bpred=bp)
        print(i, roles[i], data["tiles"][i]["apls"], flush=True)
    for i in pick5:
        img = read_rgb(i)
        cv2.imwrite(str(out / "tiles" / f"{i}.jpg"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        data["tiles"][i] = dict(ds="sn5", city=re.match(r"AOI_\d_([A-Za-z]+)", i).group(1), roles=roles[i], size=1300,
                                apls={k: round(res5[k][i], 3) for k in res5},
                                lines=dict(gt=rnd(gt5[i]), **{k: rnd(L5[k].get(i, [])) for k in L5}))
        print(i, roles[i], data["tiles"][i]["apls"], flush=True)
    (out / "data.json").write_text(json.dumps(data, separators=(",", ":")))
    # thumbnail: the "ours ahead" tile with labels and both graphs
    i = next(k for k, v in roles.items() if "ours_ahead" in v)
    im = (cv2.imread(str(out / "tiles" / f"{i}.jpg")) * 0.7).astype(np.uint8)
    for key, col, w in (("gt", (48, 194, 242), 9), ("final", (173, 208, 63), 4)):
        for ln in data["tiles"][i]["lines"][key]:
            cv2.polylines(im, [(np.asarray(ln) * 4).round().astype(np.int32)], False, col, w, cv2.LINE_AA, shift=2)
    cv2.imwrite(str(out / "thumb.jpg"), cv2.resize(im[200:880, :], (1200, 628), interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 82])
    print("wrote", out, {k: v["roles"] for k, v in data["tiles"].items()})


if __name__ == "__main__":
    main()
