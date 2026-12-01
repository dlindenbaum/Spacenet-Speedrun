# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "torchvision", "transformers>=5.0", "accelerate",
#   "opencv-python-headless", "shapely>=2", "numpy", "pillow",
# ]
# ///
"""Zero-shot SAM 3 ("building") on the SN6 test tiles, SAR and optical side by side.

Same procedure as jobs/sam3_eval.py (SN2): instances above a score threshold become polygons, overlapping instances
are suppressed in score order. SN6 tiles are 1500 px in the 0.3 m frame, so a 2x2 grid of ~750 px crops gives SAM 3
about the same pixels per metre as the 650 px SN2 tiles did. SAR is the 3-channel HH, (HV+VH)/2, VV rendering from
jobs/prep_sn6_sar.py, shown to SAM 3 as an RGB image. Scored like jobs/train_sn6_sar.py (sn6 and harness rules).
"""
import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from shapely import wkt as W
from shapely.geometry import Polygon

DEV = "cuda"
TILE = 1500
SN6_MIN_AREA = 20.0 / 0.09


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def mask_to_poly(m, eps=1.0):
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cs:
        return None
    c = cv2.approxPolyDP(max(cs, key=cv2.contourArea), eps, True)
    if len(c) < 3:
        return None
    p = Polygon(c[:, 0, :].astype(float) + 0.5)
    p = p if p.is_valid else p.buffer(0)
    return p if p.area > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/sn2")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--sar", default="/out/sn6_sar")
    ap.add_argument("--weights", default="/out/weights/sam3")
    ap.add_argument("--prompt", default="building")
    ap.add_argument("--grid", type=int, default=2)
    ap.add_argument("--modalities", default="sar,optical")
    ap.add_argument("--thresholds", default="0.2,0.3,0.4,0.5,0.6")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    root = Path(args.data)
    sys.path.insert(0, str(root / "code"))
    from metric import match_tile  # noqa
    from transformers import Sam3Model, Sam3Processor

    xds = root / "xds" / "sn6"
    labels = json.loads((xds / "labels.json").read_text())
    ids = json.loads((Path(args.sar) / "test.json").read_text())
    sar = np.load(Path(args.sar) / "test.npy", mmap_mode="r")
    pos = {i: k for k, i in enumerate(ids)}
    ids = ids[: args.limit or None]
    model = Sam3Model.from_pretrained(args.weights, torch_dtype=torch.bfloat16).to(DEV).eval()
    proc = Sam3Processor.from_pretrained(args.weights)
    ths = [float(t) for t in args.thresholds.split(",")]
    od = Path(args.out) / "sam3_sn6"
    od.mkdir(parents=True, exist_ok=True)

    def load(i, mod):
        if mod == "sar":
            return cv2.resize(np.asarray(sar[pos[i]]), (TILE, TILE), interpolation=cv2.INTER_CUBIC)
        return cv2.cvtColor(cv2.imread(str(xds / "images" / f"{i}.png")), cv2.COLOR_BGR2RGB)

    @torch.no_grad()
    def run(crop):
        inp = proc(images=Image.fromarray(crop), text=args.prompt, return_tensors="pt").to(DEV)
        inp["pixel_values"] = inp["pixel_values"].to(torch.bfloat16)
        out = model(**inp)
        r = proc.post_process_instance_segmentation(out, threshold=min(ths), mask_threshold=0.5,
                                                    target_sizes=inp.get("original_sizes").tolist())[0]
        return r["masks"].cpu().numpy().astype(bool), r["scores"].float().cpu().numpy()

    def merged(img, g):
        H, Wd = img.shape[:2]
        ov = 32 if g > 1 else 0
        st = H // g
        masks, scores = [], []
        for gy in range(g):
            for gx in range(g):
                y0, x0 = max(0, gy * st - ov), max(0, gx * st - ov)
                y1, x1 = min(H, (gy + 1) * st + ov), min(Wd, (gx + 1) * st + ov)
                if img[y0:y1, x0:x1].max() == 0:
                    continue
                m, s = run(np.ascontiguousarray(img[y0:y1, x0:x1]))
                for mm, ss in zip(m, s):
                    full = np.zeros((H, Wd), bool)
                    full[y0:y1, x0:x1] = mm
                    masks.append(full)
                    scores.append(ss)
        occ = np.zeros((H, Wd), bool)
        keep = []
        for k in np.argsort(-np.asarray(scores)):
            a = masks[k].sum()
            if a == 0 or (masks[k] & occ).sum() / a > 0.5:
                continue
            p = mask_to_poly(masks[k] & ~occ)
            occ |= masks[k]
            if p is not None:
                keep.append((float(scores[k]), p.wkt))
        return keep

    def f1d(c):
        tp, fp, fn = (int(v) for v in c)
        return dict(f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4), precision=round(tp / max(tp + fp, 1), 4),
                    recall=round(tp / max(tp + fn, 1), 4), tp=tp, fp=fp, fn=fn)

    raw = {m: {} for m in args.modalities.split(",")}

    def dump(done):
        res = {}
        for mod in raw:
            for t in ths:
                for rule in ("sn6", "harness"):
                    c = np.zeros(3, np.int64)
                    for i in done:
                        g = [W.loads(w) for w in labels[i]]
                        p = [W.loads(w) for s, w in raw[mod][i] if s >= t]
                        if rule == "sn6":
                            g = [x for x in g if x.area >= SN6_MIN_AREA]
                            p = [x for x in p if x.area >= SN6_MIN_AREA]
                        c += np.array(match_tile(g, p))
                    res[f"{mod}_{args.prompt}_g{args.grid}@{t}:{rule}"] = f1d(c)
        (od / "results.json").write_text(json.dumps(res, indent=1))
        (od / "preds.json").write_text(json.dumps(raw))
        return res

    t0 = time.time()
    for n, i in enumerate(ids):
        for mod in raw:
            raw[mod][i] = merged(load(i, mod), args.grid)
        if (n + 1) % 25 == 0:
            r = dump(ids[: n + 1])
            best = {mod: max((k for k in r if k.startswith(mod) and k.endswith("sn6")), key=lambda k: r[k]["f1"])
                    for mod in raw}
            log(f"{n + 1}/{len(ids)} {(time.time() - t0) / (n + 1):.1f}s/tile",
                {mod: (k, r[k]["f1"]) for mod, k in best.items()})
    r = dump(ids)
    for k in sorted(r, key=lambda k: -r[k]["f1"]):
        log(k, r[k])
    log("done")


if __name__ == "__main__":
    main()
