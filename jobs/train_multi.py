# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "torchvision", "timm>=1.0.9", "segmentation-models-pytorch>=0.4",
#   "opencv-python-headless", "shapely>=2", "scikit-image", "scipy", "networkx", "pandas", "numpy", "pillow",
# ]
# ///
"""HF Job (GPU): one shared model for SpaceNet buildings and roads, or any single task / dataset subset.

Every arm uses the same network, recipe, schedule and evaluation; only the training data changes:
  --tasks b|r|br   buildings, roads or both (a sample is drawn for buildings with probability --task_p, else roads)
  --roads sn3,sn5  road datasets (SN3: Vegas/Paris/Shanghai/Khartoum, SN5: Moscow/Mumbai; equal sampling share)
  --extra sn4,sn6,sn8   extra building datasets (prepare_xds.py tiles) taking --extra_frac of building samples,
                   as in train_seg.py's generalist
Each sample carries the labels of every task that exists at its pixels: SN3 tiles are exact 2 x 2 blocks of SN2
chips, so most SN3 road tiles also have building labels on some quadrants.

Model: ConvNeXt-B U-Net (ImageNet-22k), 4 sigmoid outputs: building body, border, contact (watershed instances,
as in train_seg.py) and road (a 13 px centre-line band, ~3-4 m). Images are upsampled 1.5x as in train_seg.
Loss: train_seg's weighted BCE + Dice on the building channels and BCE + Dice on the road channel, each over the
pixels where that task is labelled (per-cell validity masks), so a missing label never counts as background.
Tasks not trained have zero weight; the head is still there, so every arm is the same network.

Splits: SN2/SN3 per scripts/prepare_sn3_split.py (400 m blocks holding an SN2 val chip are test for both tasks;
no test pixel is trained on in any arm). SN5 per jobs/prep_sn5.py (1.2 km cells). SN4/6/8 per prepare_xds.py.
Evaluation (every model on every test set it has a head for):
  buildings  SN2 val F1 (thresholds tuned on SN2 tune) and, with --eval_xds, SN4/SN6/SN8 test F1 with the same
             thresholds (no labels of those datasets are used for any choice)
  roads      APLS (sn2/apls.py) on each --eval_roads test set: mean over tiles per city, mean of cities. The graph
             post-processing is tuned on a dataset's own tune split only if that dataset was trained on;
             otherwise the setting tuned on the trained road datasets is used, so an unseen dataset stays unseen.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

cv2.setNumThreads(1)
SCALE = 1.5
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
ROAD_W = 13  # road band width, native px
Q = 650  # SN2 chip
AOIS = ["AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai", "AOI_5_Khartoum"]
ROAD_AOIS = {"sn3": AOIS, "sn5": ["AOI_7_Moscow", "AOI_8_Mumbai"]}
R = A = TS = None  # roads / apls / train_seg modules, set in main


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def aoi_of(i):
    return next(a for v in ROAD_AOIS.values() for a in v if i.startswith(a + "_"))


# ------------------------------------------------------------------ data
class Canvas:
    """One training image: a grid of cells (ch x cw native px). mask: uint8 at 1.5x, bits 0-2 building
    body/border/contact, bit 3 road. bq/rq: per-cell validity; gb/gr: sampling group (dataset) per task."""

    __slots__ = ("src", "k", "mask", "bq", "rq", "cell", "gb", "gr")

    def __init__(self, src, k, bq, rq, cell, gb=None, gr=None):
        self.src, self.k, self.mask = src, k, None
        self.bq, self.rq = np.asarray(bq, bool), np.asarray(rq, bool)
        self.cell, self.gb, self.gr = cell, gb, gr


def _render(job):
    """(grid of per-cell building polygons or None, cell (ch, cw), road lines or None, canvas (H, W)) -> mask."""
    polys, (ch, cw), lines, (H, W) = job
    m = np.zeros((int(round(H * SCALE)), int(round(W * SCALE))), np.uint8)
    for r, row in enumerate(polys):
        for c, p in enumerate(row):
            if p is not None:
                sub = TS.render_masks((p, (ch, cw)))
                y, x = int(round(r * ch * SCALE)), int(round(c * cw * SCALE))
                m[y:y + sub.shape[0], x:x + sub.shape[1]] = sub
    if lines is not None:
        m |= R.render_roads(lines, m.shape, SCALE, round(ROAD_W * SCALE)) << 3
    return m


class MultiDS(torch.utils.data.Dataset):
    def __init__(self, canvases, images, crop, n, task_p, wgroups_b, wgroups_r):
        self.c, self.images, self.crop, self.n, self.task_p = canvases, images, crop, n, task_p
        self.slots, self.cum = {}, {}
        for t, attr, gattr, wg in (("b", "bq", "gb", wgroups_b), ("r", "rq", "gr", wgroups_r)):
            sl = [(j, r, c) for j, cv in enumerate(canvases) for r, c in zip(*np.nonzero(getattr(cv, attr)))]
            if not sl:
                continue
            g = [getattr(canvases[j], gattr) for j, _, _ in sl]
            area = np.array([canvases[j].cell[0] * canvases[j].cell[1] for j, _, _ in sl], np.float64)
            tot = defaultdict(float)
            for gi, ai in zip(g, area):
                tot[gi] += ai
            w = np.array([wg.get(gi, 0.0) * ai / tot[gi] for gi, ai in zip(g, area)])
            self.slots[t], self.cum[t] = sl, np.cumsum(w / w.sum())

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng()
        task = "b" if ("b" in self.slots and rng.random() < self.task_p) or "r" not in self.slots else "r"
        j, qr, qc = self.slots[task][min(int(np.searchsorted(self.cum[task], rng.random())),
                                         len(self.slots[task]) - 1)]
        cv = self.c[j]
        img = self.images[cv.src][cv.k]
        H, W = img.shape[:2]
        ch, cw = cv.cell
        s = SCALE * rng.uniform(0.8, 1.25)
        src = min(int(self.crop / s), ch, cw)
        if task == "b":  # window inside the chosen cell, exactly as train_seg
            y0 = qr * ch + rng.integers(0, ch - src + 1)
            x0 = qc * cw + rng.integers(0, cw - src + 1)
        else:  # window centred in the chosen cell, anywhere in the canvas
            y0 = int(np.clip(qr * ch + rng.integers(-src // 2, ch - src // 2 + 1), 0, H - src))
            x0 = int(np.clip(qc * cw + rng.integers(-src // 2, cw - src // 2 + 1), 0, W - src))
        im = cv2.resize(np.ascontiguousarray(img[y0:y0 + src, x0:x0 + src]), (self.crop, self.crop),
                        interpolation=cv2.INTER_LINEAR)
        mx0, my0, ms = int(x0 * SCALE), int(y0 * SCALE), int(src * SCALE)
        mk = cv2.resize(cv.mask[my0:my0 + ms, mx0:mx0 + ms], (self.crop, self.crop), interpolation=cv2.INTER_NEAREST)
        rows = np.minimum(((my0 + np.arange(ms)) / (ch * SCALE)).astype(int), cv.bq.shape[0] - 1)
        cols = np.minimum(((mx0 + np.arange(ms)) / (cw * SCALE)).astype(int), cv.bq.shape[1] - 1)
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
    """Masked train_seg.loss_fn (buildings) + masked BCE + Dice (roads). v: (B, 2, H, W) validity."""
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
    """uint8 HxWx3 (any size) -> float16 4 x (H*1.5) x (W*1.5) probabilities (4-way flip/transpose TTA)."""
    H, W = img.shape[:2]
    h, w = int(round(H * SCALE)), int(round(W * SCALE))
    P = max(-(-h // 32) * 32, -(-w // 32) * 32)  # square pad so the transpose view lines up
    im = (cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0 - MEAN) / STD
    x = np.zeros((P, P, 3), np.float32)
    x[:h, :w] = im
    x = torch.from_numpy(x.transpose(2, 0, 1)).cuda()[None]
    fs = [lambda t: t, lambda t: t.flip(-1), lambda t: t.flip(-2), lambda t: t.transpose(-1, -2)]
    out = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for f in fs if tta else fs[:1]:  # one view at a time: up to 2400 px inputs
            out = out + f(model(f(x).contiguous(memory_format=torch.channels_last)).float().sigmoid()[0])
    out = out / (4 if tta else 1)
    return out[:, :h, :w].half().cpu().numpy()


def _road_worker(job):
    """(tile id, uint8 road prob, gt lines, [pp configs]) -> (id, [apls per config], [lines per config])."""
    i, pu8, gt, cfgs = job
    prob = pu8.astype(np.float32) / 255.0
    sc = A.pixel_scale(aoi_of(i))
    res, lines = [], []
    for kw in cfgs:
        ln = R.mask_to_lines(prob, **kw)
        r = A.apls(gt, ln, sc)
        res.append(None if r is None else r["apls"])
        lines.append(ln)
    return i, res, lines


def city_mean(vals):
    per = defaultdict(list)
    for i, v in vals.items():
        if v is not None:
            per[aoi_of(i)].append(v)
    city = {a: float(np.mean(v)) for a, v in sorted(per.items())}
    return (float(np.mean(list(city.values()))) if city else 0.0), city, {a: len(v) for a, v in per.items()}


def pooled_f1(c):
    tp, fp, fn = c
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(f1=round(2 * p * r / max(p + r, 1e-9), 4), precision=round(p, 4), recall=round(r, 4),
                tp=int(tp), fp=int(fp), fn=int(fn))


# ------------------------------------------------------------------ main
def main():
    global R, A, TS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/sn2")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--road_root", default="/out", help="holds sn3/ (prep_sn3.py) and sn5/ (prep_sn5.py)")
    ap.add_argument("--run", required=True)
    ap.add_argument("--tasks", default="br", choices=["b", "r", "br"])
    ap.add_argument("--roads", default="sn3", help="road datasets to train on")
    ap.add_argument("--extra", default="", help="extra building datasets (xds), e.g. sn4,sn6,sn8")
    ap.add_argument("--extra_frac", type=float, default=0.6, help="share of building samples from --extra")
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
    ap.add_argument("--eval_roads", default="sn3,sn5", help="road test sets scored when roads are evaluated")
    ap.add_argument("--eval_xds", default="sn4,sn6,sn8", help="building test sets scored besides SN2 val")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: this many canvases / eval tiles per set")
    args = ap.parse_args()
    t_start = time.time()
    root = Path(args.data)
    sys.path.insert(0, str(root / "code"))
    import apls as _A  # noqa
    import roads as _R  # noqa
    import train_seg as _TS  # noqa
    from metric import load_solution_csv, match_tile, score, write_solution_csv  # noqa
    from shapely import wkt as _wkt

    A, R, TS = _A, _R, _TS
    eval_tasks = args.eval_tasks or args.tasks
    roads_train = [d for d in args.roads.split(",") if d] if "r" in args.tasks else []
    extra = [d for d in args.extra.split(",") if d] if "b" in args.tasks else []
    rr = Path(args.road_root)
    joint = json.loads((root / "sn3" / "joint_split.json").read_text())
    rsplit = {"sn3": {k: joint[k] for k in ("road_train", "road_tune", "road_test")},
              "sn5": json.loads((rr / "sn5" / "split.json").read_text())}
    road_gt = {d: json.loads((rr / d / "road_labels.json").read_text()) for d in ROAD_AOIS}
    gt = {}
    for a in AOIS:
        gt.update(load_solution_csv(root / "labels" / f"{a}_solutions.csv"))

    # images: uint8 shards, copied to local disk on first use and memory-mapped
    images, where = {}, {}
    shard_dir = {"sn2": root / "shards", "sn3": rr / "sn3" / "shards", "sn5": rr / "sn5" / "shards"}

    def need(name):
        for a in (AOIS if name in ("sn2", "sn3") else ROAD_AOIS["sn5"]):
            if (name, a) in images:
                continue
            t = time.time()
            local = Path("/tmp") / f"{name}_{a}.npy"
            if not local.exists():
                os.system(f"cp {shard_dir[name] / f'{a}.npy'} {local}")
            images[(name, a)] = np.load(local, mmap_mode="r")
            for k, i in enumerate(json.loads((shard_dir[name] / f"{a}.json").read_text())):
                where[(name, i)] = ((name, a), k)
            log("shard", name, a, images[(name, a)].shape, f"{time.time() - t:.0f}s")

    def load(name, i):
        need(name)
        src, k = where[(name, i)]
        return np.ascontiguousarray(images[src][k])

    def load_xds(ds):
        d = root / "xds" / ds
        lab = json.loads((d / "labels.json").read_text())
        sp = json.loads((d / "splits.json").read_text())
        return d, lab, sp, json.loads((d / "meta.json").read_text())

    def read_png(d, i):
        return cv2.cvtColor(cv2.imread(str(d / "images" / f"{i}.png")), cv2.COLOR_BGR2RGB)

    out_dir = Path(args.out) / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    import segmentation_models_pytorch as smp

    model = smp.Unet(encoder_name=args.encoder, encoder_weights=True, classes=4)
    model = model.cuda().to(memory_format=torch.channels_last)
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location="cuda"))
        log("loaded", args.init_from)

    if not args.eval_only:
        btrain = set(joint["building_train"]) if "b" in args.tasks else set()
        btune = set(joint["building_tune"])
        canvases, jobs_ = [], []
        lim = (lambda L: L[:args.limit]) if args.limit else (lambda L: L)
        sn3_roads = "sn3" in roads_train
        in_tile = set()
        if "b" in args.tasks or sn3_roads:  # SN3 tiles (roads and/or the SN2 chips they contain)
            need("sn3")
            for i in lim(joint["road_train"]):
                quads = joint["quads"][i]
                bq = [[bool(c and c in btrain) for c in row] for row in quads]
                rq = [[sn3_roads and not (c and c in btune) for c in row] for row in quads]
                if not (np.any(bq) or np.any(rq)):
                    continue
                in_tile |= {c for row in quads for c in row if c}
                src, k = where[("sn3", i)]
                canvases.append(Canvas(src, k, bq, rq, (Q, Q), "sn2", "sn3"))
                jobs_.append(([[gt.get(c, []) if bq[r][cc] else None for cc, c in enumerate(row)]
                               for r, row in enumerate(quads)], (Q, Q), road_gt["sn3"][i] if sn3_roads else None,
                              (2 * Q, 2 * Q)))
        if "b" in args.tasks:  # SN2 chips not inside an SN3 road-train tile
            need("sn2")
            for c in lim([c for c in joint["building_train"] if c not in in_tile]):
                src, k = where[("sn2", c)]
                canvases.append(Canvas(src, k, [[True]], [[False]], (Q, Q), "sn2"))
                jobs_.append(([[gt.get(c, [])]], (Q, Q), None, (Q, Q)))
        if "sn5" in roads_train:
            need("sn5")
            for i in lim(rsplit["sn5"]["road_train"]):
                src, k = where[("sn5", i)]
                canvases.append(Canvas(src, k, [[False]], [[True]], (1300, 1300), None, "sn5"))
                jobs_.append(([[None]], (1300, 1300), road_gt["sn5"][i], (1300, 1300)))
        for ds in extra:
            d, lab, sp, _ = load_xds(ds)
            tids = lim(sp.get("train", []))
            with ThreadPoolExecutor(16) as ex:
                ims = list(ex.map(lambda i: read_png(d, i), tids))
            images[("xds", ds)] = ims
            for k, (i, im) in enumerate(zip(tids, ims)):
                canvases.append(Canvas(("xds", ds), k, [[True]], [[False]], im.shape[:2], ds))
                jobs_.append(([[[_wkt.loads(w) for w in lab[i]]]], im.shape[:2], None, im.shape[:2]))
            log("extra", ds, len(tids), "tiles")
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            masks = pool.map(_render, jobs_, chunksize=8)
        for cv, m in zip(canvases, masks):
            cv.mask = m
        del jobs_, masks
        wg_b = {"sn2": 1.0 - (args.extra_frac if extra else 0.0)}
        wg_b.update({ds: args.extra_frac / len(extra) for ds in extra})
        wg_r = {d: 1.0 / len(roads_train) for d in roads_train}
        stats = defaultdict(int)
        for cv in canvases:
            stats[f"b:{cv.gb}"] += int(cv.bq.sum())
            stats[f"r:{cv.gr}"] += int(cv.rq.sum())
        log(f"canvases {len(canvases)}", {k: v for k, v in stats.items() if v}, "weights", wg_b, wg_r,
            f"{time.time() - t_start:.0f}s")
        task_p = {"b": 1.0, "r": 0.0, "br": args.task_p}[args.tasks]
        wb, wr = float("b" in args.tasks), args.road_w * float("r" in args.tasks)
        ds_ = MultiDS(canvases, images, args.crop, args.steps * args.bs, task_p, wg_b, wg_r)
        dl = torch.utils.data.DataLoader(ds_, batch_size=args.bs, num_workers=args.workers, drop_last=True,
                                         pin_memory=True, persistent_workers=True, prefetch_factor=4)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        warm = 500
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
        model.train()
        t0, run, cnt = time.time(), defaultdict(float), defaultdict(int)
        for step, (x, y, v) in enumerate(dl):
            x = x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)
            y, v = y.cuda(non_blocking=True), v.cuda(non_blocking=True)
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
                run, cnt = defaultdict(float), defaultdict(int)
            if (step + 1) % 4000 == 0:
                torch.save(model.state_dict(), out_dir / "model.pt")
            if time.time() - t_start > args.max_hours * 3600:
                log("time budget hit, stopping at step", step + 1)
                break
        del dl, ds_, canvases
        images = {k: v for k, v in images.items() if k[0] != "xds"}
        torch.save(model.state_dict(), out_dir / "model.pt")
        log("saved checkpoint", f"{time.time() - t_start:.0f}s")

    model.eval()
    res = dict(run=args.run, tasks=args.tasks, road_train_sets=roads_train, extra=extra, steps=args.steps,
               encoder=args.encoder, task_p=args.task_p, road_w=args.road_w, extra_frac=args.extra_frac)
    lim = (lambda L: L[:args.limit]) if args.limit else (lambda L: L)

    def save():
        res["wall_minutes"] = round((time.time() - t_start) / 60, 1)
        (out_dir / "results.json").write_text(json.dumps(res, indent=1))

    # ---------------- buildings: SN2 tune -> thresholds, val -> F1; same thresholds on SN4/6/8 test
    if "b" in eval_tasks:
        tune_ids, val_ids = lim(joint["building_tune"]), lim(joint["building_val"])

        def run_pp(probs, kw):
            with ThreadPoolExecutor(12) as ex:
                return dict(zip(probs, ex.map(lambda i: TS.postprocess(probs[i], **kw), list(probs))))

        tp = {i: predict(model, load("sn2", i))[:3] for i in tune_ids}
        best = None
        for kw in [dict(t_mask=tm, t_seed=ts, min_seed=ms) for tm in (0.3, 0.4, 0.5) for ts in (0.6, 0.7, 0.8)
                   for ms in (30, 60, 100)]:
            r = score(gt, run_pp(tp, kw), list(tp))
            if best is None or r["overall_f1"] > best[1]["overall_f1"]:
                best = (kw, r)
        del tp
        log("building pp", best[0], best[1]["overall_f1"])
        vp = {i: predict(model, load("sn2", i))[:3] for i in val_ids}
        pred = run_pp(vp, best[0])
        rb = score(gt, pred, val_ids)
        rb["postproc"], rb["tune_f1"] = best[0], best[1]["overall_f1"]
        inter = union = 0
        for i in val_ids:
            pm = cv2.resize(vp[i][0].astype(np.float32), (Q, Q), interpolation=cv2.INTER_AREA) > 0.5
            gm = cv2.resize(TS.render_masks(gt.get(i, [])) & 1, (Q, Q), interpolation=cv2.INTER_NEAREST) > 0
            inter += int((pm & gm).sum())
            union += int((pm | gm).sum())
        rb["building_pixel_iou"] = inter / max(union, 1)
        res["buildings"] = {"sn2": rb}
        write_solution_csv(pred, out_dir / "val_predictions.csv")
        log("BUILDINGS sn2", rb["overall_f1"], {a: rb[a]["f1"] for a in AOIS if a in rb})
        del vp
        save()
        for ds in [d for d in args.eval_xds.split(",") if d]:
            d, lab, sp, meta = load_xds(ds)
            ids = lim(sp["test"])
            t0 = time.time()
            groups = defaultdict(lambda: np.zeros(3, np.int64))
            pool = ThreadPoolExecutor(8)

            def fin(i, prob):
                return i, match_tile([_wkt.loads(w) for w in lab[i]], TS.postprocess(prob, **best[0]))

            futs = [pool.submit(fin, i, predict(model, read_png(d, i))[:3]) for i in ids]
            for f in futs:
                i, c = f.result()
                m = meta[i]
                groups["all"] += c
                for key in ("band", "region"):
                    if key in m:
                        groups[f"{key}:{m[key]}"] += c
            rx = {g: pooled_f1(c) for g, c in sorted(groups.items())}
            if ds == "sn4" and all(f"band:{b}" in rx for b in ("NADIR", "OFF", "VOFF")):
                rx["mean_of_bands_f1"] = round(float(np.mean([rx[f"band:{b}"]["f1"]
                                                              for b in ("NADIR", "OFF", "VOFF")])), 4)
            rx["n_tiles"] = len(ids)
            res["buildings"][ds] = rx
            log("BUILDINGS", ds, {k: (v["f1"] if isinstance(v, dict) else v) for k, v in rx.items()},
                f"{time.time() - t0:.0f}s")
            save()

    # ---------------- roads: tune -> graph post-processing, test -> APLS
    if "r" in eval_tasks:
        cfgs = [dict(thr=t, spur_px=s, bridge_px=b) for t in (0.3, 0.4, 0.5) for s in (10, 25) for b in (0, 25)]
        sets = [d for d in args.eval_roads.split(",") if d]
        sets = [d for d in sets if d in roads_train] + [d for d in sets if d not in roads_train]
        res["roads"] = {}
        own_pp = {}

        def infer(name, ids):
            out = {}
            for k, i in enumerate(ids):
                img = load(name, i)
                p = cv2.resize(predict(model, img)[3].astype(np.float32), (img.shape[1], img.shape[0]),
                               interpolation=cv2.INTER_AREA)
                out[i] = (np.clip(p, 0, 1) * 255).round().astype(np.uint8)
                if (k + 1) % 100 == 0:
                    log("road infer", name, k + 1, "/", len(ids))
            return out

        def apls_many(probs, gts, cf):
            with ProcessPoolExecutor(os.cpu_count(), mp_context=mp.get_context("fork")) as ex:
                return list(ex.map(_road_worker, [(i, probs[i], gts[i], cf) for i in probs], chunksize=2))

        for ds in sets:
            rs, rg = rsplit[ds], road_gt[ds]
            if ds in roads_train or not own_pp:  # tune on this dataset (trained on it, or nothing else to use)
                tp = infer(ds, lim(rs["road_tune"]))
                out = apls_many(tp, rg, cfgs)
                grid = [city_mean({i: r[k] for i, r, _ in out})[0] for k in range(len(cfgs))]
                kb = int(np.argmax(grid))
                own_pp[ds] = (cfgs[kb], grid[kb], list(zip(cfgs, grid)))
                log("road pp", ds, cfgs[kb], round(grid[kb], 4))
                del tp
            pp_src = ds if ds in own_pp else next(iter(own_pp))
            pp = own_pp[pp_src][0]
            sp = infer(ds, lim(rs["road_test"]))
            out = apls_many(sp, rg, [pp])
            overall, city, n = city_mean({i: r[0] for i, r, _ in out})
            inter = union = 0
            for i in sp:
                pm = sp[i] > 127
                gm = R.render_roads(rg[i], pm.shape, 1.0, ROAD_W) > 0
                inter += int((pm & gm).sum())
                union += int((pm | gm).sum())
            res["roads"][ds] = dict(overall_apls=overall, per_city=city, n_tiles=n, postproc=pp,
                                    postproc_tuned_on=pp_src, tune_apls=own_pp[pp_src][1],
                                    tune_grid=own_pp[pp_src][2], in_training=ds in roads_train,
                                    road_pixel_iou=inter / max(union, 1),
                                    empty_tiles_predicted_empty=[sum(1 for i, r, ln in out if r[0] is None and
                                                                     not ln[0]),
                                                                 sum(1 for i, r, _ in out if r[0] is None)],
                                    per_tile={i: r[0] for i, r, _ in out})
            log("ROADS", ds, round(overall, 4), {a: round(v, 4) for a, v in city.items()},
                "pixel IoU", round(inter / max(union, 1), 4))
            with open(out_dir / f"road_test_predictions_{ds}.csv", "w") as f:
                f.write("ImageId,WKT_Pix\n")
                for i, _, lines in out:
                    for ln in lines[0] or [None]:
                        w = "LINESTRING EMPTY" if ln is None else \
                            "LINESTRING (" + ", ".join(f"{x:.2f} {y:.2f}" for x, y in ln) + ")"
                        f.write(f'{i},"{w}"\n')
            np.savez_compressed(out_dir / f"road_test_probs_u8_{ds}.npz",
                                **{i: cv2.resize(v, (650, 650), interpolation=cv2.INTER_AREA) for i, v in sp.items()})
            save()
    save()
    log("done", res["wall_minutes"], "min")


if __name__ == "__main__":
    main()
