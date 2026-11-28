# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "torchvision", "timm>=1.0.9", "segmentation-models-pytorch>=0.4",
#   "opencv-python-headless", "shapely>=2", "scikit-image", "scipy", "networkx", "pandas", "numpy", "pillow",
# ]
# ///
"""HF Job (GPU): one model for SpaceNet 2 buildings and SpaceNet 3 roads, or either task alone.

Every arm uses the same network, data, schedule and evaluation; only --tasks changes:
  b   buildings only   (the 0.755 recipe, on the joint split's 7,280 building chips)
  r   roads only       (SN3 road-train tiles)
  br  both: each sample is drawn for buildings or roads with probability 1/2, and carries the labels of BOTH
      tasks wherever they exist (SN3 tiles are exact 2 x 2 blocks of SN2 chips, so most road tiles also have
      building labels on some quadrants)

Model: ConvNeXt-B U-Net (ImageNet-22k), 4 sigmoid outputs: building body, border, contact (watershed instances,
as in train_seg.py) and road (a 13 px ~ 3.5-4 m wide centre-line band). Images are upsampled 1.5x as in train_seg.
Loss: train_seg's weighted BCE + Dice on the building channels and BCE + Dice on the road channel, each computed
only over pixels where that task is labelled (per-quadrant validity masks), so partial labels never count as
"background". A task outside --tasks has zero weight; its head is still there, so all arms are the same network.

Data split (scripts/prepare_sn3_split.py): 400 m blocks containing an SN2 val chip are test for both tasks; no
test pixel is trained on in any arm. Buildings: tune/val exactly as before (val = 1,037 chips). Roads: 149 tune
tiles choose the graph post-processing, 599 test tiles are scored with APLS (sn2/apls.py), mean over tiles per
city, overall = mean of the four cities (the SN3 leaderboard rule).
"""
import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

cv2.setNumThreads(1)
SCALE = 1.5
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
ROAD_W = 13  # px at native 0.3 m
Q = 650  # SN2 chip
QM = int(Q * SCALE)  # 975: chip size at model scale
AOIS = ["AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai", "AOI_5_Khartoum"]
R = None  # roads module, set in main
TS = None  # train_seg module


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ data
class Canvas:
    """One training image: an SN3 tile (2 x 2 quadrants) or a stand-alone SN2 chip (1 x 1).
    mask: uint8 at 1.5x, bits 0-2 building body/border/contact, bit 3 road. bq/rq: per-quadrant validity."""

    __slots__ = ("src", "k", "mask", "bq", "rq")

    def __init__(self, src, k, mask, bq, rq):
        self.src, self.k, self.mask, self.bq, self.rq = src, k, mask, np.asarray(bq, bool), np.asarray(rq, bool)


def _render_tile(job):
    chip_polys, lines = job  # chip_polys: 2x2 of list-of-polygons or None
    n = len(chip_polys)
    m = np.zeros((n * QM, n * QM), np.uint8)
    for r in range(n):
        for c in range(n):
            if chip_polys[r][c] is not None:
                m[r * QM:(r + 1) * QM, c * QM:(c + 1) * QM] = TS.render_masks(chip_polys[r][c])
    if lines is not None:
        m |= R.render_roads(lines, m.shape, SCALE, round(ROAD_W * SCALE)) << 3
    return m


class MultiDS(torch.utils.data.Dataset):
    def __init__(self, canvases, images, crop, n, task_p):
        self.c, self.images, self.crop, self.n, self.task_p = canvases, images, crop, n, task_p
        self.bslots = [(j, r, cc) for j, cv in enumerate(canvases) for r, cc in zip(*np.nonzero(cv.bq))]
        self.rslots = [(j, r, cc) for j, cv in enumerate(canvases) for r, cc in zip(*np.nonzero(cv.rq))]

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng()
        task = "b" if rng.random() < self.task_p else "r"
        slots = self.bslots if task == "b" else self.rslots
        j, qr, qc = slots[rng.integers(len(slots))]
        cv = self.c[j]
        img = self.images[cv.src][cv.k]
        H = img.shape[0]
        s = SCALE * rng.uniform(0.8, 1.25)
        src = min(int(self.crop / s), Q)
        if task == "b":  # window inside the chosen chip, exactly as train_seg
            y0 = qr * Q + rng.integers(0, Q - src + 1)
            x0 = qc * Q + rng.integers(0, Q - src + 1)
        else:  # window overlapping the chosen quadrant, anywhere in the canvas
            y0 = int(np.clip(qr * Q + rng.integers(-src // 2, Q - src // 2 + 1), 0, H - src))
            x0 = int(np.clip(qc * Q + rng.integers(-src // 2, Q - src // 2 + 1), 0, H - src))
        im = cv2.resize(np.ascontiguousarray(img[y0:y0 + src, x0:x0 + src]), (self.crop, self.crop),
                        interpolation=cv2.INTER_LINEAR)
        mx0, my0, ms = int(x0 * SCALE), int(y0 * SCALE), int(src * SCALE)
        mk = cv2.resize(cv.mask[my0:my0 + ms, mx0:mx0 + ms], (self.crop, self.crop), interpolation=cv2.INTER_NEAREST)
        rows = np.minimum((my0 + np.arange(ms)) // QM, cv.bq.shape[0] - 1)
        cols = np.minimum((mx0 + np.arange(ms)) // QM, cv.bq.shape[1] - 1)
        val = np.stack([cv.bq[rows[:, None], cols[None, :]], cv.rq[rows[:, None], cols[None, :]]]).astype(np.uint8)
        val = np.stack([cv2.resize(v, (self.crop, self.crop), interpolation=cv2.INTER_NEAREST) for v in val])
        if rng.random() < 0.5:
            im, mk, val = im[:, ::-1], mk[:, ::-1], val[:, :, ::-1]
        r = rng.integers(4)
        im, mk, val = np.rot90(im, r), np.rot90(mk, r), np.rot90(val, r, axes=(1, 2))
        im = im.astype(np.float32) / 255.0
        if rng.random() < 0.8:
            im = np.clip((im - 0.5) * rng.uniform(0.8, 1.2) + 0.5 + rng.uniform(-0.1, 0.1), 0, 1)
            im = im ** rng.uniform(0.8, 1.25)
        y = np.stack([(mk >> b) & 1 for b in range(4)]).astype(np.float32)
        x = torch.from_numpy(((im - MEAN) / STD).transpose(2, 0, 1).copy())
        return x, torch.from_numpy(y.copy()), torch.from_numpy(val.astype(np.float32).copy())


def loss_fn(logits, y, v, wb, wr):
    """Masked versions of train_seg.loss_fn (buildings) and BCE + Dice (roads). v: (B, 2, H, W) validity."""
    p = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    out, parts = 0.0, {}
    vb, vr = v[:, :1], v[:, 1:]
    if wb and vb.sum() > 0:
        w = torch.tensor([1.0, 0.5, 2.0], device=y.device)[None, :, None, None]
        lb = (bce[:, :3] * w * vb).sum() / (3 * vb.sum())
        inter = (p[:, :3] * y[:, :3] * vb).sum((0, 2, 3))
        dice = 1 - (2 * inter + 1) / ((p[:, :3] * vb).sum((0, 2, 3)) + (y[:, :3] * vb).sum((0, 2, 3)) + 1)
        lb = lb + (dice * torch.tensor([1.0, 0.5, 0.5], device=y.device)).sum() / 2
        out, parts["b"] = out + wb * lb, lb.item()
    if wr and vr.sum() > 0:
        lr = (bce[:, 3:] * vr).sum() / vr.sum()
        inter = (p[:, 3:] * y[:, 3:] * vr).sum()
        lr = lr + 1 - (2 * inter + 1) / ((p[:, 3:] * vr).sum() + (y[:, 3:] * vr).sum() + 1)
        out, parts["r"] = out + wr * lr, lr.item()
    return out, parts


# ------------------------------------------------------------------ inference
@torch.no_grad()
def predict(model, img, tta=True):
    """uint8 HxWx3 (any size) -> float16 4 x (H*1.5) x (W*1.5) probabilities."""
    H, W = img.shape[:2]
    h, w = int(round(H * SCALE)), int(round(W * SCALE))
    ph, pw = -(-h // 32) * 32, -(-w // 32) * 32
    im = (cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0 - MEAN) / STD
    x = np.zeros((ph, pw, 3), np.float32)
    x[:h, :w] = im
    x = torch.from_numpy(x.transpose(2, 0, 1)).cuda()[None]
    xs = [x, x.flip(-1), x.flip(-2), x.transpose(-1, -2)] if tta else [x]
    outs = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for k, xi in enumerate(xs):  # one at a time: 1952 px tiles
            o = model(xi.contiguous(memory_format=torch.channels_last)).float().sigmoid()[0]
            outs.append([o, o.flip(-1), o.flip(-2), o.transpose(-1, -2)][k] if tta else o)
    out = sum(outs) / len(outs)
    return out[:, :h, :w].half().cpu().numpy()


def road_prob_native(prob4, hw):
    return cv2.resize(prob4[3].astype(np.float32), (hw[1], hw[0]), interpolation=cv2.INTER_AREA)


def _road_worker(job):
    """(tile id, uint8 road prob, gt lines, aoi, [pp configs]) -> (id, [apls per config], [lines per config])."""
    i, pu8, gt, aoi, cfgs = job
    prob = pu8.astype(np.float32) / 255.0
    sc = A.pixel_scale(aoi)
    res, lines = [], []
    for kw in cfgs:
        ln = R.mask_to_lines(prob, **kw)
        r = A.apls(gt, ln, sc)
        res.append(None if r is None else r["apls"])
        lines.append(ln)
    return i, res, lines


A = None


# ------------------------------------------------------------------ main
def main():
    global R, TS, A
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/sn2")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--sn3", default="/out/sn3", help="output of jobs/prep_sn3.py")
    ap.add_argument("--run", required=True)
    ap.add_argument("--tasks", default="br", choices=["b", "r", "br"])
    ap.add_argument("--task_p", type=float, default=0.5, help="br: probability a sample is drawn for buildings")
    ap.add_argument("--road_w", type=float, default=1.0, help="road loss weight")
    ap.add_argument("--encoder", default="tu-convnext_base.fb_in22k_ft_in1k")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max_hours", type=float, default=4.0)
    ap.add_argument("--init_from", default="")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--eval_tasks", default="", help="default: the trained tasks")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only this many canvases / eval tiles")
    args = ap.parse_args()
    t_start = time.time()
    root = Path(args.data)
    sys.path.insert(0, str(root / "code"))
    import apls as _A  # noqa
    import roads as _R  # noqa
    import train_seg as _TS  # noqa
    from metric import AOIS as _M_AOIS, load_solution_csv, score  # noqa
    A, R, TS = _A, _R, _TS
    eval_tasks = args.eval_tasks or args.tasks

    split = json.loads((root / "sn3" / "joint_split.json").read_text())
    sn3 = Path(args.sn3)
    road_gt = json.loads((sn3 / "road_labels.json").read_text())
    gt = {}
    for a in AOIS:
        gt.update(load_solution_csv(root / "labels" / f"{a}_solutions.csv"))

    # images: SN2 chips and SN3 tiles as memory-mapped uint8 shards copied to local disk
    images, where = {}, {}
    for name, d, suffix in (("sn2", root / "shards", ""), ("sn3", sn3 / "shards", "_sn3")):
        for a in AOIS:
            t = time.time()
            local = Path("/tmp") / f"{a}{suffix}.npy"
            if not local.exists():
                os.system(f"cp {d / f'{a}.npy'} {local}")
            images[(name, a)] = np.load(local, mmap_mode="r")
            for k, i in enumerate(json.loads((d / f"{a}.json").read_text())):
                where[(name, i)] = ((name, a), k)
            log("shard", name, a, images[(name, a)].shape, f"{time.time() - t:.0f}s")

    out_dir = Path(args.out) / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    import segmentation_models_pytorch as smp

    model = smp.Unet(encoder_name=args.encoder, encoder_weights=True, classes=4)
    model = model.cuda().to(memory_format=torch.channels_last)
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location="cuda"))
        log("loaded", args.init_from)

    if not args.eval_only:
        btrain = set(split["building_train"])
        btune = set(split["building_tune"])
        canvases, jobs_ = [], []
        in_tile = set()
        for i in split["road_train"]:
            quads = split["quads"][i]
            in_tile |= {c for row in quads for c in row if c}
            bq = [[bool(c and c in btrain) for c in row] for row in quads]
            rq = [[not (c and c in btune) for c in row] for row in quads]
            src, k = where[("sn3", i)]
            canvases.append(Canvas(src, k, None, bq, rq))
            jobs_.append(([[gt.get(c, []) if bq[r][cc] else None for cc, c in enumerate(row)]
                           for r, row in enumerate(quads)], road_gt[i]))
        for c in split["building_train"]:
            if c in in_tile:
                continue
            src, k = where[("sn2", c)]
            canvases.append(Canvas(src, k, None, [[True]], [[False]]))
            jobs_.append(([[gt.get(c, [])]], None))
        if args.limit:
            canvases, jobs_ = canvases[:args.limit // 2] + canvases[-args.limit // 2:], \
                jobs_[:args.limit // 2] + jobs_[-args.limit // 2:]
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            masks = pool.map(_render_tile, jobs_, chunksize=8)
        for cv, m in zip(canvases, masks):
            cv.mask = m
        del jobs_, masks
        nb = sum(int(cv.bq.sum()) for cv in canvases)
        nr = sum(int(cv.rq.sum()) for cv in canvases)
        log(f"canvases {len(canvases)}: building chips {nb}, road quadrants {nr}", f"{time.time() - t_start:.0f}s")
        task_p = {"b": 1.0, "r": 0.0, "br": args.task_p}[args.tasks]
        wb, wr = float("b" in args.tasks), args.road_w * float("r" in args.tasks)
        ds = MultiDS(canvases, images, args.crop, args.steps * args.bs, task_p)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, num_workers=args.workers, drop_last=True,
                                         pin_memory=True, persistent_workers=True, prefetch_factor=4)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        warm = 500
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
        model.train()
        t0, run, cnt = time.time(), {"tot": 0.0, "b": 0.0, "r": 0.0}, {"b": 0, "r": 0}
        for step, (x, y, v) in enumerate(dl):
            x = x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)
            y, v = y.cuda(non_blocking=True), v.cuda(non_blocking=True)
            if not wb:
                v[:, 0] = 0
            if not wr:
                v[:, 1] = 0
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss, parts = loss_fn(logits.float(), y, v, wb, wr)
            if not torch.is_tensor(loss):
                continue
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run["tot"] += loss.item()
            for k_, val_ in parts.items():
                run[k_] += val_
                cnt[k_] += 1
            if (step + 1) % 200 == 0:
                el = time.time() - t0
                log(f"step {step + 1}/{args.steps} loss {run['tot'] / 200:.4f} "
                    f"b {run['b'] / max(cnt['b'], 1):.4f} r {run['r'] / max(cnt['r'], 1):.4f} "
                    f"lr {sched.get_last_lr()[0]:.2e} {(step + 1) / el:.2f} it/s "
                    f"eta {(args.steps - step - 1) / ((step + 1) / el) / 60:.1f} min")
                run, cnt = {"tot": 0.0, "b": 0.0, "r": 0.0}, {"b": 0, "r": 0}
            if (step + 1) % 4000 == 0:
                torch.save(model.state_dict(), out_dir / "model.pt")
            if time.time() - t_start > args.max_hours * 3600:
                log("time budget hit, stopping at step", step + 1)
                break
        del dl, ds
        torch.save(model.state_dict(), out_dir / "model.pt")
        log("saved checkpoint", f"{time.time() - t_start:.0f}s")

    model.eval()
    res = dict(run=args.run, tasks=args.tasks, steps=args.steps, encoder=args.encoder, task_p=args.task_p,
               road_w=args.road_w)

    def load(kind, i):
        src, k = where[(kind, i)]
        return np.ascontiguousarray(images[src][k])

    # ---------------- buildings: SN2 tune -> thresholds, val -> F1
    if "b" in eval_tasks:
        tune_ids, val_ids = split["building_tune"], split["building_val"]
        if args.limit:
            tune_ids, val_ids = tune_ids[:args.limit], val_ids[:args.limit]

        def infer(ids):
            return {i: predict(model, load("sn2", i))[:3] for i in ids}

        def run_pp(probs, kw):
            with ThreadPoolExecutor(12) as ex:
                return dict(zip(probs, ex.map(lambda i: TS.postprocess(probs[i], **kw), list(probs))))

        tp = infer(tune_ids)
        best = None
        for kw in [dict(t_mask=tm, t_seed=ts, min_seed=ms) for tm in (0.3, 0.4, 0.5) for ts in (0.6, 0.7, 0.8)
                   for ms in (30, 60, 100)]:
            r = score(gt, run_pp(tp, kw), list(tp))
            if best is None or r["overall_f1"] > best[1]["overall_f1"]:
                best = (kw, r)
        del tp
        log("building pp", best[0], best[1]["overall_f1"])
        vp = infer(val_ids)
        pred = run_pp(vp, best[0])
        rb = score(gt, pred, val_ids)
        rb["postproc"], rb["tune_f1"] = best[0], best[1]["overall_f1"]
        # pixel IoU of the body channel (as in results/supervised/convnextb_pixel_miou.json)
        inter = union = 0
        for i in val_ids:
            pm = cv2.resize(vp[i][0].astype(np.float32), (Q, Q), interpolation=cv2.INTER_AREA) > 0.5
            gm = cv2.resize(TS.render_masks(gt.get(i, [])) & 1, (Q, Q), interpolation=cv2.INTER_NEAREST) > 0
            inter += int((pm & gm).sum())
            union += int((pm | gm).sum())
        rb["building_pixel_iou"] = inter / max(union, 1)
        res["buildings"] = rb
        log("BUILDINGS", json.dumps({k: rb[k] for k in rb if k != "per_tile"})[:1500])
        from metric import write_solution_csv

        write_solution_csv(pred, out_dir / "val_predictions.csv")
        del vp

    # ---------------- roads: SN3 tune -> graph post-processing, test -> APLS
    if "r" in eval_tasks:
        tune_ids, test_ids = split["road_tune"], split["road_test"]
        if args.limit:
            tune_ids, test_ids = tune_ids[:args.limit], test_ids[:args.limit]
        aoi = lambda i: next(a for a in AOIS if i.startswith(a + "_"))

        def infer_roads(ids):
            out = {}
            for k, i in enumerate(ids):
                img = load("sn3", i)
                out[i] = (np.clip(road_prob_native(predict(model, img), img.shape[:2]), 0, 1) * 255).round() \
                    .astype(np.uint8)
                if (k + 1) % 100 == 0:
                    log("road infer", k + 1, "/", len(ids))
            return out

        cfgs = [dict(thr=t, spur_px=s, bridge_px=b) for t in (0.3, 0.4, 0.5) for s in (10, 25) for b in (0, 25)]
        tp = infer_roads(tune_ids)
        with ProcessPoolExecutor(os.cpu_count(), mp_context=mp.get_context("fork")) as ex:
            out = list(ex.map(_road_worker, [(i, tp[i], road_gt[i], aoi(i), cfgs) for i in tune_ids], chunksize=2))

        def city_mean(vals_by_id):
            per = {}
            for i, v in vals_by_id.items():
                if v is not None:
                    per.setdefault(aoi(i), []).append(v)
            city = {a: float(np.mean(v)) for a, v in sorted(per.items())}
            return float(np.mean(list(city.values()))) if city else 0.0, city, {a: len(v) for a, v in per.items()}

        tune_scores = [city_mean({i: r[k] for i, r, _ in out})[0] for k in range(len(cfgs))]
        kbest = int(np.argmax(tune_scores))
        log("road pp grid", list(zip([json.dumps(c) for c in cfgs], np.round(tune_scores, 4))))
        del tp, out
        sp = infer_roads(test_ids)
        with ProcessPoolExecutor(os.cpu_count(), mp_context=mp.get_context("fork")) as ex:
            out = list(ex.map(_road_worker, [(i, sp[i], road_gt[i], aoi(i), [cfgs[kbest]]) for i in test_ids],
                              chunksize=2))
        overall, city, n = city_mean({i: r[0] for i, r, _ in out})
        # pixel IoU of the road band against the rendered labels
        inter = union = 0
        for i in test_ids:
            pm = sp[i] > 127
            gm = R.render_roads(road_gt[i], pm.shape, 1.0, ROAD_W) > 0
            inter += int((pm & gm).sum())
            union += int((pm | gm).sum())
        rr = dict(overall_apls=overall, per_city=city, n_tiles=n, postproc=cfgs[kbest],
                  tune_apls=tune_scores[kbest], tune_grid=list(zip(cfgs, tune_scores)), road_pixel_iou=inter / max(union, 1),
                  per_tile={i: r[0] for i, r, _ in out})
        res["roads"] = rr
        log("ROADS", json.dumps({k: rr[k] for k in rr if k not in ("per_tile", "tune_grid")}))
        with open(out_dir / "road_test_predictions.csv", "w") as f:
            f.write("ImageId,WKT_Pix\n")
            for i, _, lines in out:
                for ln in lines[0] or [None]:
                    w = "LINESTRING EMPTY" if ln is None else \
                        "LINESTRING (" + ", ".join(f"{x:.2f} {y:.2f}" for x, y in ln) + ")"
                    f.write(f'{i},"{w}"\n')
        np.savez_compressed(out_dir / "road_test_probs_u8.npz", **{i: cv2.resize(v, (650, 650),
                            interpolation=cv2.INTER_AREA) for i, v in sp.items()})
    res["wall_minutes"] = round((time.time() - t_start) / 60, 1)
    (out_dir / "results.json").write_text(json.dumps(res, indent=1))
    log("done", res["wall_minutes"], "min")


if __name__ == "__main__":
    main()
