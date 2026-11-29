# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "torchvision", "timm>=1.0.9", "segmentation-models-pytorch>=0.4",
#   "opencv-python-headless", "shapely>=2", "scikit-image", "scipy", "networkx", "pandas", "numpy", "pillow",
# ]
# ///
"""HF Job (GPU): road-native model for SpaceNet 3 / 5 (section 13b), replacing the reused building recipe.

Changes against jobs/train_multi.py --tasks r (APLS 0.636 on SN3 test), each switchable for ablation:
  --scale 1.0 --crop 1024   native 0.3 m and ~300 m of context per sample (was 1.5x upsampling, ~100 m)
  --kp 1                    two extra outputs trained from the label graph: junctions (degree >= 3) and true road
                            ends (degree-1 nodes away from the tile border), as 10 px disks. The audit showed road
                            ends dominate the APLS loss; graph extraction can use these maps to tell a real dead
                            end from a break (sn2/roads.py, scripts/road_extract_dev.py)
  --encoder resnet34        with --scale 1 --crop 512 --kp 0: a 2018-style single model on our split
Everything else is as before: U-Net, BCE + Dice, AdamW cosine, flips/rot90/scale/photometric jitter, bf16, 4-view
TTA, same SN3 block split and the same road-valid quadrants as the roads-only run in train_multi.py.
Outputs (<out>/<run>/): model.pt, results.json (APLS with the plain threshold-skeleton extraction, tuned on the
tune tiles, for comparability), probs_<ds>_<split>.npz (uint8 HxWxC native: road, junction, end) for CPU-side
extraction development.
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

cv2.setNumThreads(1)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
AOIS = {"sn3": ["AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai", "AOI_5_Khartoum"],
        "sn5": ["AOI_7_Moscow", "AOI_8_Mumbai"]}
KP_R = 10  # keypoint disk radius, native px
R = A = None
ARGS = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def aoi_of(i):
    return next(a for v in AOIS.values() for a in v if i.startswith(a + "_"))


def keypoints(lines, size=1300, border=8, touch=4.0):
    """Label graph -> (junction points, end points) in pixels. Ends within `border` px of the tile edge are roads
    leaving the tile, not ends; an end lying within `touch` px of another road is an unshared-vertex junction."""
    from shapely.geometry import Point

    g = A.graph_from_lines(lines, min_component=0)
    deg = defaultdict(int)
    for u, v, _ in g.edges.values():
        deg[u] += 1
        deg[v] += 1
    junc, ends = [], []
    for n, (x, y) in g.nodes.items():
        if deg[n] >= 3:
            junc.append((x, y))
        elif deg[n] == 1:
            if min(x, y, size - x, size - y) < border:
                continue
            others = [ln for u, v, ln in g.edges.values() if n not in (u, v)]
            if others and min(ln.distance(Point(x, y)) for ln in others) < touch:
                junc.append((x, y))
            else:
                ends.append((x, y))
    return junc, ends


def render(job):
    """lines -> uint8 native mask: bit0 road band, bit1 junction disks, bit2 end disks, bit3 main-road band
    (--major: road types 1-5, i.e. without "unclassified" and cart tracks)."""
    lines, width, kp, major = (job + (None,))[:4]
    m = R.render_roads(lines, (1300, 1300), 1.0, width)
    if major is not None:
        m |= R.render_roads(major, (1300, 1300), 1.0, width) << 3
    if kp and lines:
        junc, ends = keypoints(lines)
        for bit, pts in ((1, junc), (2, ends)):
            k = np.zeros_like(m)
            for x, y in pts:
                cv2.circle(k, (int(round(x)), int(round(y))), KP_R, 1, -1)
            m |= k << bit
    return m


class RoadDS(torch.utils.data.Dataset):
    def __init__(self, items, images, crop, scale, n, n_ch):
        self.items, self.images, self.crop, self.scale, self.n, self.n_ch = items, images, crop, scale, n, n_ch
        w = np.array([it[3].mean() for it in items], np.float64)
        self.cum = np.cumsum(w / w.sum())

    def __len__(self):
        return self.n

    def __getitem__(self, _):
        rng = np.random.default_rng()
        for _try in range(20):
            src_key, k, mask, valid = self.items[min(int(np.searchsorted(self.cum, rng.random())), len(self.items) - 1)]
            s = self.scale * rng.uniform(0.8, 1.25)
            src = min(int(self.crop / s), 1300)
            y0, x0 = rng.integers(0, 1300 - src + 1, 2)
            q = 1300 // valid.shape[0]
            rows = np.minimum((y0 + np.arange(src)) // q, valid.shape[0] - 1)
            cols = np.minimum((x0 + np.arange(src)) // q, valid.shape[1] - 1)
            val = valid[rows[:, None], cols[None, :]].astype(np.uint8)
            if val.any():
                break
        C = self.crop
        im = cv2.resize(np.ascontiguousarray(self.images[src_key][k][y0:y0 + src, x0:x0 + src]), (C, C),
                        interpolation=cv2.INTER_AREA if src > C else cv2.INTER_LINEAR)
        mk = cv2.resize(mask[y0:y0 + src, x0:x0 + src], (C, C), interpolation=cv2.INTER_NEAREST)
        val = cv2.resize(val, (C, C), interpolation=cv2.INTER_NEAREST)
        if rng.random() < 0.5:
            im, mk, val = im[:, ::-1], mk[:, ::-1], val[:, ::-1]
        r = rng.integers(4)
        im, mk, val = np.rot90(im, r), np.rot90(mk, r), np.rot90(val, r)
        im = im.astype(np.float32) / 255.0
        if rng.random() < 0.8:
            im = np.clip((im - 0.5) * rng.uniform(0.8, 1.2) + 0.5 + rng.uniform(-0.1, 0.1), 0, 1)
            im = im ** rng.uniform(0.8, 1.25)
        y = np.stack([(mk >> b) & 1 for b in range(self.n_ch)]).astype(np.float32)
        x = torch.from_numpy(((im - MEAN) / STD).transpose(2, 0, 1).copy())
        return x, torch.from_numpy(y.copy()), torch.from_numpy(val.astype(np.float32).copy())[None]


def loss_fn(logits, y, v, w):
    """Masked BCE + Dice per channel; w = per-channel weights."""
    p = torch.sigmoid(logits)
    bce = (F.binary_cross_entropy_with_logits(logits, y, reduction="none") * v).sum((0, 2, 3)) / v.sum().clamp(min=1)
    inter = (p * y * v).sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / ((p * v).sum((0, 2, 3)) + (y * v).sum((0, 2, 3)) + 1)
    per = bce + dice
    return (per * w).sum(), per.detach()


@torch.no_grad()
def predict(model, img, scale):
    """uint8 HxWx3 -> uint8 HxWxC probabilities at native resolution (4-view TTA at `scale`)."""
    H, W = img.shape[:2]
    h, w = int(round(H * scale)), int(round(W * scale))
    P = -(-max(h, w) // 32) * 32
    im = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    x = np.zeros((P, P, 3), np.float32)
    x[:h, :w] = (im.astype(np.float32) / 255.0 - MEAN) / STD
    x = torch.from_numpy(x.transpose(2, 0, 1)).cuda()[None]
    fs = [lambda t: t, lambda t: t.flip(-1), lambda t: t.flip(-2), lambda t: t.transpose(-1, -2)]
    out = 0
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for f in fs:
            out = out + f(model(f(x).contiguous(memory_format=torch.channels_last)).float().sigmoid()[0])
    out = (out / 4)[:, :h, :w].cpu().numpy().transpose(1, 2, 0)
    if scale != 1:
        out = cv2.resize(out, (W, H), interpolation=cv2.INTER_AREA if scale > 1 else cv2.INTER_LINEAR)
        out = out[..., None] if out.ndim == 2 else out
    return (np.clip(out, 0, 1) * 255).round().astype(np.uint8)


def _worker(job):
    i, pu8, gt, cfgs = job
    prob = pu8.astype(np.float32) / 255.0
    sc = A.pixel_scale(aoi_of(i))
    out = []
    for kw in cfgs:
        r = A.apls(gt, R.mask_to_lines(prob, **kw), sc)
        out.append(None if r is None else r["apls"])
    return i, out


def city_mean(vals):
    per = defaultdict(list)
    for i, v in vals.items():
        if v is not None:
            per[aoi_of(i)].append(v)
    city = {a: float(np.mean(v)) for a, v in sorted(per.items())}
    return (float(np.mean(list(city.values()))) if city else 0.0), city


def main():
    global R, A, ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/sn2")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--road_root", default="/out")
    ap.add_argument("--run", required=True)
    ap.add_argument("--roads", default="sn3")
    ap.add_argument("--eval_sets", default="", help="default: --roads")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--crop", type=int, default=1024)
    ap.add_argument("--kp", type=int, default=1)
    ap.add_argument("--major", type=int, default=0, help="add a main-road output (SN3 road types 1-5; needs "
                    "sn3/road_labels_typed.json from scripts/prepare_sn3_types.py); scored against main-road labels")
    ap.add_argument("--kp_w", type=float, default=0.5)
    ap.add_argument("--road_width", type=int, default=13)
    ap.add_argument("--encoder", default="tu-convnext_base.fb_in22k_ft_in1k")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=6)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--workers", type=int, default=11)
    ap.add_argument("--max_hours", type=float, default=5.0)
    ap.add_argument("--init_from", default="")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ARGS = ap.parse_args()
    t_start = time.time()
    root, rr = Path(args.data), Path(args.road_root)
    sys.path.insert(0, str(root / "code"))
    import apls as _A  # noqa
    import roads as _R  # noqa

    A, R = _A, _R
    n_ch = 4 if args.major else 3 if args.kp else 1
    assert not args.major or args.kp, "--major builds on the keypoint model (channels road, junction, end, main)"
    train_sets = [d for d in args.roads.split(",") if d]
    eval_sets = [d for d in (args.eval_sets or args.roads).split(",") if d]
    joint = json.loads((root / "sn3" / "joint_split.json").read_text())
    split = {"sn3": joint, "sn5": json.loads((rr / "sn5" / "split.json").read_text())}
    gt = {d: json.loads((rr / d / "road_labels.json").read_text()) for d in set(train_sets + eval_sets)}
    major = None
    if args.major:
        typed = json.loads((rr / "sn3" / "road_labels_typed.json").read_text())
        major = {i: [l for t, l in v if 1 <= t <= 5] for i, v in typed.items()}
    lim = (lambda L: L[:args.limit]) if args.limit else (lambda L: L)

    images, where = {}, {}
    for d in set(train_sets + eval_sets):
        for a in AOIS[d]:
            t = time.time()
            local = Path("/tmp") / f"{d}_{a}.npy"
            if not local.exists():
                os.system(f"cp {rr / d / 'shards' / f'{a}.npy'} {local}")
            images[(d, a)] = np.load(local, mmap_mode="r")
            for k, i in enumerate(json.loads((rr / d / "shards" / f"{a}.json").read_text())):
                where[i] = ((d, a), k)
            log("shard", d, a, images[(d, a)].shape, f"{time.time() - t:.0f}s")

    out_dir = Path(args.out) / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    import segmentation_models_pytorch as smp

    model = smp.Unet(encoder_name=args.encoder, encoder_weights=True if args.encoder.startswith("tu-") else "imagenet",
                     classes=n_ch).cuda().to(memory_format=torch.channels_last)
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location="cuda"))

    if not args.eval_only:
        btune = set(joint["building_tune"])
        ids, valids = [], []
        for d in train_sets:
            for i in lim(split[d]["road_train"]):
                if d == "sn3":  # same road-valid quadrants as train_multi.py --tasks r
                    v = np.array([[not (c and c in btune) for c in row] for row in joint["quads"][i]], bool)
                else:
                    v = np.ones((1, 1), bool)
                if v.any():
                    ids.append((d, i))
                    valids.append(v)
        with mp.get_context("fork").Pool(os.cpu_count()) as pool:
            masks = pool.map(render, [(gt[d][i], args.road_width, args.kp) + ((major.get(i, []),) if major else ())
                                      for d, i in ids], chunksize=8)
        items = [(where[i][0], where[i][1], m, v) for (d, i), m, v in zip(ids, masks, valids)]
        frac = [float(np.mean([(m >> b) & 1 for m in masks[:200]])) for b in range(n_ch)]
        log(f"train tiles {len(items)}; positive fraction per channel {np.round(frac, 5).tolist()}",
            f"{time.time() - t_start:.0f}s")
        ds = RoadDS(items, images, args.crop, args.scale, args.steps * args.bs, n_ch)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, num_workers=args.workers, drop_last=True,
                                         pin_memory=True, persistent_workers=True, prefetch_factor=4)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1, (s + 1) / 500) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
        w = torch.tensor([1.0] + [args.kp_w] * 2 * bool(args.kp) + [1.0] * bool(args.major)).cuda()  # main roads weigh as roads
        model.train()
        t0, run = time.time(), torch.zeros(n_ch).cuda()
        for step, (x, y, v) in enumerate(dl):
            x = x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)
            y, v = y.cuda(non_blocking=True), v.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss, per = loss_fn(logits.float(), y, v, w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run += per
            if (step + 1) % 200 == 0:
                el = time.time() - t0
                log(f"step {step + 1}/{args.steps} loss road/junc/end/main {(run / 200).cpu().numpy().round(4).tolist()} "
                    f"lr {sched.get_last_lr()[0]:.2e} {(step + 1) / el:.2f} it/s "
                    f"eta {(args.steps - step - 1) / ((step + 1) / el) / 60:.1f} min")
                run.zero_()
            if (step + 1) % 4000 == 0:
                torch.save(model.state_dict(), out_dir / "model.pt")
            if time.time() - t_start > args.max_hours * 3600:
                log("time budget hit at step", step + 1)
                break
        del dl, ds, items, masks
        torch.save(model.state_dict(), out_dir / "model.pt")
        log("saved checkpoint", f"{time.time() - t_start:.0f}s")

    model.eval()
    res = {k: getattr(args, k) for k in ("run", "roads", "scale", "crop", "kp", "major", "road_width", "encoder", "steps", "bs")}
    res["roads_eval"] = {}
    cfgs = [dict(thr=t, spur_px=s, bridge_px=0) for t in (0.3, 0.4, 0.5) for s in (10, 25)]

    def infer(ids):
        out = {}
        for k, i in enumerate(ids):
            src, kk = where[i]
            out[i] = predict(model, np.ascontiguousarray(images[src][kk]), args.scale)
            if (k + 1) % 100 == 0:
                log("infer", k + 1, "/", len(ids))
        return out

    def score(probs, gts, cf, ch=0):
        with ProcessPoolExecutor(os.cpu_count(), mp_context=mp.get_context("fork")) as ex:
            return dict(ex.map(_worker, [(i, probs[i][..., ch], gts[i], cf) for i in probs], chunksize=2))

    def tuned(tp, sp, gts, ch):
        o = score(tp, gts, cfgs, ch)
        grid = [city_mean({i: r[k] for i, r in o.items()})[0] for k in range(len(cfgs))]
        kb = int(np.argmax(grid))
        o = score(sp, gts, [cfgs[kb]], ch)
        overall, city = city_mean({i: r[0] for i, r in o.items()})
        return dict(overall_apls=overall, per_city=city, postproc=cfgs[kb], tune_apls=grid[kb],
                    per_tile={i: r[0] for i, r in o.items()})

    for d in eval_sets:
        tp = infer(lim(split[d]["road_tune"]))
        np.savez_compressed(out_dir / f"probs_{d}_road_tune.npz", **tp)
        o = score(tp, gt[d], cfgs)
        grid = [city_mean({i: r[k] for i, r in o.items()})[0] for k in range(len(cfgs))]
        kb = int(np.argmax(grid))
        log("tune", d, cfgs[kb], round(grid[kb], 4))
        sp = infer(lim(split[d]["road_test"]))
        np.savez_compressed(out_dir / f"probs_{d}_road_test.npz", **sp)
        if major and d == "sn3":  # main roads only: the main-road output vs the all-road output, both vs main-road labels
            res["main_roads"] = {"main_output": tuned(tp, sp, major, 3), "all_roads_output": tuned(tp, sp, major, 0)}
            log("MAIN ROADS", {k: round(v["overall_apls"], 4) for k, v in res["main_roads"].items()})
        del tp
        o = score(sp, gt[d], [cfgs[kb]])
        overall, city = city_mean({i: r[0] for i, r in o.items()})
        res["roads_eval"][d] = dict(overall_apls=overall, per_city=city, postproc=cfgs[kb], tune_apls=grid[kb],
                                    tune_grid=list(zip(cfgs, grid)), per_tile={i: r[0] for i, r in o.items()})
        log("ROADS", d, round(overall, 4), {a: round(v, 4) for a, v in city.items()})
        res["wall_minutes"] = round((time.time() - t_start) / 60, 1)
        (out_dir / "results.json").write_text(json.dumps(res, indent=1))
        del sp
    log("done", round((time.time() - t_start) / 60, 1), "min")


if __name__ == "__main__":
    main()
