# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "torchvision", "timm>=1.0.9", "segmentation-models-pytorch>=0.4",
#   "opencv-python-headless", "shapely>=2", "scikit-image", "scipy", "numpy",
# ]
# ///
"""HF Job (GPU): score SpaceNet-4 ensembles and dump per-building features for a false-positive filter.

Members are run directories written by `train_sn4.py --no_eval` (model.pt + config.json), or legacy checkpoints
"path/model.pt@scale" (angle input, no position input, no flips). Each member predicts at its own internal scale with
its own conditioning; probabilities are resized to --scale and averaged.

1. Tuning tiles (~5 % of training locations, never trained on): every --combos ensemble is post-processed over the
   full threshold grid, every single member over a small grid. The combo with the best tuned mean-of-bands F1 wins.
2. Test tiles (the 40 held-out locations): the chosen combo over the full grid; each single member with its own
   tuned settings.
3. For the chosen combo, every predicted building in tune and test, for every grid setting, is written with its
   features, best IoU and whether it is a true positive (inst_{tune,test}.npz): the FP filter and finer threshold
   choices are then fitted offline on tune and applied to test once, with no further GPU time.
Metric: per-building F1 at IoU >= 0.5 pooled per look-angle band, mean of the three bands (the SN4 challenge metric).
"""
import argparse
import hashlib
import itertools
import json
import sys
import time
from collections import defaultdict, deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

cv2.setNumThreads(1)
BANDS = ("NADIR", "OFF", "VOFF")
T = None
SCALE = 2.0


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def collect_of(tid):
    return tid.split("_")[0]


def f1(c):
    tp, fp, fn = c
    return 2 * tp / max(2 * tp + fp + fn, 1)


def band_of(ang):
    return "NADIR" if ang <= 25 else ("OFF" if ang < 40 else "VOFF")


# ------------------------------------------------------------------ worker side
def pp_task(args):
    """One tile: for each (variant, settings, dump) post-process and match. Probabilities cross the process
    boundary once per variant."""
    gt_wkt, jobs = args
    from shapely import wkt as W
    from metric import _clean
    import sn4_pp as P
    gt = _clean([W.loads(s) for s in gt_wkt])
    out = []
    for prob, kws, dump in jobs:
        prob = prob.astype(np.float32)
        res = []
        for kw in kws:
            polys, feats = P.postprocess_feats(prob, SCALE, **kw)
            tpf, best, tp, fp, fn = P.match_detail(gt, polys)
            res.append(((tp, fp, fn), (feats, best, tpf) if dump else None))
        out.append(res)
    return len(gt), out


def _init_worker(code_dirs, scale):
    global SCALE
    SCALE = scale
    for d in code_dirs:
        sys.path.insert(0, d)


# ------------------------------------------------------------------ main side
class Member:
    def __init__(self, spec, meta, default_collects, a):
        if "@" in spec:  # legacy checkpoint: path@scale[@flip] (flip: trained with flips, keeps flip TTA)
            ck, sc, *opt = spec.split("@")
            cfg = {"encoder": a.encoder, "scale": float(sc), "cond": True, "pos": False,
                   "no_geo_aug": "flip" not in opt, "collects": default_collects}
            cfg["in_ch"] = 3 + 1 + len(cfg["collects"])
            self.name = Path(ck).parent.name
        else:
            ck = str(Path(spec) / "model.pt")
            cfg = json.loads((Path(spec) / "config.json").read_text())
            self.name = Path(spec).name
        self.cfg, self.meta = cfg, meta
        self.cidx = {c: k for k, c in enumerate(cfg["collects"])}
        m = T.build_model(cfg["encoder"], in_ch=cfg["in_ch"]).cuda().to(memory_format=torch.channels_last).eval()
        m.load_state_dict(torch.load(ck, map_location="cuda"))
        self.model = m

    def cond(self, tid):
        c = self.cfg
        v = np.zeros(c["in_ch"] - 3, np.float32)
        v[0] = self.meta[tid]["angle"] / 54.0
        v[1 + self.cidx[collect_of(tid)]] = 1.0
        if c.get("pos"):
            e, n = (int(x) for x in self.meta[tid]["loc"].split("_"))
            v[-2] = (e - c["pos_lo"][0]) / (c["pos_hi"][0] - c["pos_lo"][0])
            v[-1] = (n - c["pos_lo"][1]) / (c["pos_hi"][1] - c["pos_lo"][1])
        return v

    @torch.no_grad()
    def predict(self, img, tid, out_hw):
        """-> float32 (3, *out_hw) probabilities at the post-processing scale."""
        sc = self.cfg["scale"]
        H, W = img.shape[:2]
        h, w = int(round(H * sc)), int(round(W * sc))
        im = cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
        im = ((im - T.MEAN[:3]) / T.STD[:3]).transpose(2, 0, 1)
        cv_ = self.cond(tid)
        ph, pw = (h + 31) // 32 * 32, (w + 31) // 32 * 32
        x = np.zeros((3 + len(cv_), ph, pw), np.float32)
        x[:3, :h, :w] = im
        x[3:] = cv_[:, None, None]
        x = torch.from_numpy(x).cuda()[None]
        views = [(lambda t: t, lambda t: t)]
        if not self.cfg.get("no_geo_aug", True):  # flip-trained models keep their flip TTA
            views += [(lambda t: t.flip(-1), lambda t: t.flip(-1)), (lambda t: t.flip(-2), lambda t: t.flip(-2)),
                      (lambda t: t.transpose(-1, -2), lambda t: t.transpose(-1, -2))]
        acc = 0
        for f, inv in views:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                acc = acc + inv(self.model(f(x).contiguous(memory_format=torch.channels_last)).float().sigmoid())
        p = (acc / len(views))[0, :, :h, :w]
        if (h, w) != tuple(out_hw):
            p = torch.nn.functional.interpolate(p[None], size=tuple(out_hw), mode="bilinear", align_corners=False)[0]
        return p.cpu().numpy()


def main():
    global T, SCALE
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/sn2")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--xds", default="/out/xds/sn4n")
    ap.add_argument("--run", required=True)
    ap.add_argument("--members", required=True, help="comma list: run dirs, or legacy ckpt@scale")
    ap.add_argument("--combos", default="all", help="semicolon list of member-index lists, e.g. 'all;0,1,2'")
    ap.add_argument("--encoder", default="tu-convnext_base.fb_in22k_ft_in1k", help="for legacy members")
    ap.add_argument("--scale", type=float, default=2.0, help="post-processing scale")
    ap.add_argument("--tune_pct", type=int, default=5)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--no_singles", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    t0 = time.time()
    SCALE = a.scale
    code = [str(Path(a.data) / "code"), str(Path(__file__).parent)]
    for c in code:
        sys.path.insert(0, c)
    import train_seg as _T
    T = _T

    d = Path(a.xds)
    labels = json.loads((d / "labels.json").read_text())
    meta = json.loads((d / "meta.json").read_text())
    sp = json.loads((d / "splits.json").read_text())
    collects = sorted({collect_of(i) for i in meta})
    is_tune = lambda tid: int(hashlib.md5((meta[tid]["loc"] + "sn4tune").encode()).hexdigest(), 16) % 100 < a.tune_pct
    tune_ids = [i for i in sp["train"] if is_tune(i)]
    test_ids = sp["test"]
    if a.limit:
        tune_ids, test_ids = tune_ids[:a.limit], test_ids[:a.limit]
    members = [Member(s, meta, collects, a) for s in a.members.split(",")]
    log("members", [(m.name, m.cfg["encoder"], m.cfg["scale"], m.cfg.get("pos")) for m in members])
    combos = [list(range(len(members))) if c.strip() == "all" else [int(x) for x in c.split(",")]
              for c in a.combos.split(";")]
    ms_f = (a.scale / 1.5) ** 2
    grid = [dict(t_mask=tm, t_seed=ts, min_seed=int(round(ms * ms_f))) for tm, ts, ms in
            itertools.product((0.2, 0.25, 0.3, 0.4), (0.7, 0.8, 0.9), (60, 120))]
    small = [dict(t_mask=tm, t_seed=ts, min_seed=int(round(ms * ms_f))) for tm, ts, ms in
             ((0.3, 0.8, 60), (0.4, 0.8, 120), (0.3, 0.9, 60), (0.4, 0.9, 120))]
    log(f"tune {len(tune_ids)} tiles, test {len(test_ids)}, combos {combos}, grid {len(grid)}, workers {a.workers}")

    packed = {}
    pdir = d / "images_packed"
    if (pdir / "index.json").exists():  # read only the shards holding tune/test tiles, keep their PNG bytes
        import pickle
        pidx = json.loads((pdir / "index.json").read_text())
        want = set(tune_ids) | set(test_ids)
        for k in sorted({pidx[i] for i in want}):
            sh = pickle.loads((pdir / f"shard_{k:03d}.pkl").read_bytes())
            packed.update({i: b for i, b in sh.items() if i in want})
        log("packed images", len(packed), f"{time.time() - t0:.0f}s")

    def load(i):
        b = packed.get(i) or (d / "images" / f"{i}.png").read_bytes()
        return cv2.cvtColor(cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

    pool = ProcessPoolExecutor(a.workers, initializer=_init_worker, initargs=(code, a.scale))

    def run(ids, variants, dump_name=None):
        """variants: list of (key, member indices, settings, dump). Returns counts[key][setting][band|angle] and
        instance dumps for variants with dump=True."""
        counts = {k: [defaultdict(lambda: np.zeros(3, np.int64)) for _ in kws] for k, _, kws, _ in variants}
        dumps = {k: [] for k, _, _, dump in variants if dump}
        need = sorted({i for _, mi, _, _ in variants for i in mi})
        pending = deque()

        def drain(block_until):
            while len(pending) > block_until:
                tid, fut = pending.popleft()
                n_gt, out = fut.result()
                ang, band = meta[tid]["angle"], meta[tid]["band"]
                for (k, _, kws, dump), res in zip(variants, out):
                    for si, (c, det) in enumerate(res):
                        counts[k][si][band] += c
                        counts[k][si][f"angle:{ang:02d}"] += c
                        if det is not None:
                            feats, best, tpf = det
                            dumps[k].append((tid, si, n_gt, feats, best, tpf))

        with ThreadPoolExecutor(6) as ex:
            for n, (tid, img) in enumerate(zip(ids, ex.map(load, ids)), 1):
                hw = (int(round(img.shape[0] * a.scale)), int(round(img.shape[1] * a.scale)))
                probs = {j: torch.from_numpy(members[j].predict(img, tid, hw)) for j in need}
                jobs = []
                for _, mi, kws, dump in variants:
                    p = sum(probs[j] for j in mi) / len(mi)
                    jobs.append((p.half().numpy(), kws, dump))
                pending.append((tid, pool.submit(pp_task, (labels[tid], jobs))))
                drain(2 * a.workers)
                if n % 200 == 0:
                    log("tiles", n, "/", len(ids), f"{time.time() - t0:.0f}s")
            drain(0)
        return counts, dumps

    def summarize(cnt, kws, choose=None):
        """choose: {band: setting index} or None (pick the best per band)."""
        if choose is None:
            choose = {b: int(np.argmax([f1(c[b]) for c in cnt])) for b in BANDS}
        c = {b: cnt[choose[b]][b] for b in BANDS}
        bands = {b: round(f1(c[b]), 4) for b in BANDS}
        per_angle = {}
        for b in BANDS:
            for k, v in cnt[choose[b]].items():
                if k.startswith("angle") and band_of(int(k.split(":")[1])) == b:
                    per_angle[k.split(":")[1]] = round(f1(v), 4)
        return {"mean_of_bands_f1": round(float(np.mean(list(bands.values()))), 4), **bands,
                "pp": {b: kws[choose[b]] for b in BANDS}, "choose": choose,
                "precision_recall": {b: [round(c[b][0] / max(c[b][0] + c[b][1], 1), 4),
                                         round(c[b][0] / max(c[b][0] + c[b][2], 1), 4)] for b in BANDS},
                "per_angle": dict(sorted(per_angle.items()))}

    def save_dump(rows, path):
        tids = sorted({r[0] for r in rows})
        ti = {t: k for k, t in enumerate(tids)}
        ngt = {r[0]: r[2] for r in rows}
        feats = np.concatenate([r[3] for r in rows]) if rows else np.zeros((0, 12), np.float32)
        np.savez_compressed(
            path, tile_ids=np.array(tids), feats=feats.astype(np.float32),
            tile=np.concatenate([np.full(len(r[3]), ti[r[0]], np.int32) for r in rows]),
            setting=np.concatenate([np.full(len(r[3]), r[1], np.int16) for r in rows]),
            best_iou=np.concatenate([r[4] for r in rows]).astype(np.float16),
            tp=np.concatenate([r[5] for r in rows]),
            n_gt=np.array([ngt[t] for t in tids], np.int32))

    out_dir = Path(a.out) / a.run
    out_dir.mkdir(parents=True, exist_ok=True)
    res = {"members": [{"name": m.name, **{k: m.cfg.get(k) for k in ("encoder", "scale", "pos", "no_geo_aug", "steps")}}
                       for m in members], "combos": combos, "grid": grid, "n_tune": len(tune_ids),
           "n_test": len(test_ids)}

    # ---- 1. tune
    variants = [(f"combo{ci}", c, grid, True) for ci, c in enumerate(combos)]
    if not a.no_singles and len(members) > 1:
        variants += [(f"single{j}", [j], small, False) for j in range(len(members))]
    cnt, dumps = run(tune_ids, variants)
    res["tune"] = {k: summarize(cnt[k], kws) for k, _, kws, _ in variants}
    for k, v in res["tune"].items():
        log("tune", k, v["mean_of_bands_f1"], {b: v[b] for b in BANDS})
    best = max(range(len(combos)), key=lambda ci: res["tune"][f"combo{ci}"]["mean_of_bands_f1"])
    res["chosen_combo"] = combos[best]
    save_dump(dumps[f"combo{best}"], out_dir / "inst_tune.npz")
    del dumps
    log("chosen combo", combos[best], [members[j].name for j in combos[best]])

    # ---- 2. test: chosen combo (full grid, dumped) + singles with their tuned settings
    tv = [("ens", combos[best], grid, True)]
    if not a.no_singles and len(members) > 1:
        for j in range(len(members)):
            ch = res["tune"][f"single{j}"]["choose"]
            tv.append((f"single{j}", [j], [small[i] for i in sorted(set(ch.values()))], False))
    cnt, dumps = run(test_ids, tv)
    save_dump(dumps["ens"], out_dir / "inst_test.npz")
    tune_choose = res["tune"][f"combo{best}"]["choose"]
    res["test"] = {"ens_tuned_pp": summarize(cnt["ens"], grid, tune_choose),
                   "ens_oracle_pp_DO_NOT_REPORT": summarize(cnt["ens"], grid)}
    for k, mi, kws, _ in tv[1:]:
        j = mi[0]
        ch = res["tune"][k]["choose"]
        sel = sorted(set(ch.values()))
        res["test"][k + "_" + members[j].name] = summarize(cnt[k], kws, {b: sel.index(ch[b]) for b in BANDS})
    for k, v in res["test"].items():
        log("test", k, v["mean_of_bands_f1"], {b: v[b] for b in BANDS})
    res["wall_s"] = round(time.time() - t0)
    (out_dir / "ens_results.json").write_text(json.dumps(res, indent=1))
    log("done", res["wall_s"], "s")


if __name__ == "__main__":
    main()
