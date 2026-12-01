# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "torchvision", "timm>=1.0.9", "segmentation-models-pytorch>=0.4",
#   "opencv-python-headless", "shapely>=2", "scikit-image", "pandas", "numpy", "tqdm", "pillow",
# ]
# ///
"""HF Job (GPU): SpaceNet 6 building footprints from SAR (the challenge task), or from optical on the same tiles.

Same recipe as the SN2 model (jobs/train_seg.py: ConvNeXt-B U-Net, body/border/contact, watershed), on the
leakage-free geographic SN6 split we already use (300 test tiles, 61 strips). SAR comes from jobs/prep_sn6_sar.py:
HH, (HV+VH)/2, VV at 0.5 m, resampled to the optical tiles' 0.3 m frame, so labels and split are shared exactly.

SAR-specific choices (from the SN6 paper and the top-5 write-ups):
  --align 1   tiles from strips imaged looking the other way (SAR_orientations.txt flag 1) are rotated 180 degrees
              before the network and the output is rotated back, so layover always points the same way
              (baseline paper and motokimura did this; the winner fed the flag as an input instead)
  --aug lr    only left-right flips: the look direction is along the image y axis, so an x mirror keeps it,
              while vertical flips and 90-degree rotations change it (the winner: "Left-right flip helps, rotation
              and upside-down not"); the same flips are used as test-time augmentation
  --init_from an optical checkpoint (e.g. the generalist) = optical pretraining, then SAR fine-tuning
              (the 2020 baseline: 0.135 -> 0.21; motokimura: "slightly")
Scoring: per-building F1 at IoU >= 0.5 pooled over the test tiles, under two rules:
  sn6      the challenge rule: buildings under 20 m^2 (80 px at 0.5 m) ignored on both sides
  harness  our usual rule (polygons under 20 px at 0.3 m, ~1.8 m^2, ignored), as in README section 8
--fuse 1     multi-look fusion: SN6 images the same ground from many overlapping strips (each test tile overlaps
              ~13 other test tiles). Each tile's probability map is averaged with those of the other tiles of the same
              split covering the same ground (aligned by UTM bounds, no-data excluded), inside the tile's own valid
              footprint. Strips register to each other within ~0.2-0.35 m. Only SAR images are used, no labels;
              with Capella/Umbra this is fusing repeat collects. Thresholds are re-picked on the fused tune maps.
Watershed thresholds are picked on a geographic tune split carved from train (one 1 km cell: 88 tiles; the 235 train tiles within
50 m of it are dropped, leaving 1,172), maximising the sn6-rule F1. The test tiles are never used for any choice.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

cv2.setNumThreads(1)
T = None
TILE = 1500  # 900 px at 0.5 m -> 0.3 m frame of the optical tiles / labels
SN6_MIN_AREA = 20.0 / 0.09  # 20 m^2 in 0.3 m pixels


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def rot180(p):
    from shapely import affinity
    return affinity.rotate(p, 180, origin=(TILE / 2, TILE / 2))


class SarDS(torch.utils.data.Dataset):
    def __init__(self, imgs, masks, crop, n, aug, pol="all", rot_jitter=0.0, domain_aug=0):
        self.imgs, self.masks, self.crop, self.n, self.aug = imgs, masks, crop, n, aug
        self.pol, self.rot_jitter, self.domain_aug = pol, rot_jitter, domain_aug

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng()
        k = rng.integers(len(self.imgs))
        img, msk = self.imgs[k], self.masks[k]
        if isinstance(msk, bytes):
            msk = cv2.imdecode(np.frombuffer(msk, np.uint8), cv2.IMREAD_UNCHANGED)
        H, W = img.shape[:2]
        s = T.SCALE * rng.uniform(0.8, 1.25)
        src = min(int(self.crop / s), H, W)
        for _ in range(10):  # avoid crops that are mostly no-data (strip edges)
            y0, x0 = rng.integers(0, H - src + 1), rng.integers(0, W - src + 1)
            if (img[y0:y0 + src:8, x0:x0 + src:8].max(2) > 0).mean() > 0.3:
                break
        win = img[y0:y0 + src, x0:x0 + src]
        if self.pol != "all":  # single polarisation, repeated into the 3 input channels
            c = {"hh": 0, "vv": 2}.get(self.pol, None)
            c = c if c is not None else int(rng.choice([0, 2]))
            win = np.repeat(np.ascontiguousarray(win[..., c:c + 1]), 3, axis=2)
        im = cv2.resize(win, (self.crop, self.crop), interpolation=cv2.INTER_LINEAR)
        mx0, my0, msrc = int(x0 * T.SCALE), int(y0 * T.SCALE), int(src * T.SCALE)
        mk = cv2.resize(msk[my0:my0 + msrc, mx0:mx0 + msrc], (self.crop, self.crop), interpolation=cv2.INTER_NEAREST)
        if self.aug in ("lr", "all") and rng.random() < 0.5:
            im, mk = im[:, ::-1], mk[:, ::-1]
        if self.aug == "all":
            r = rng.integers(4)
            im, mk = np.rot90(im, r), np.rot90(mk, r)
        if self.rot_jitter:  # residual look-direction error of spaceborne scenes after rotating the sensor to the top
            M = cv2.getRotationMatrix2D((self.crop / 2, self.crop / 2), rng.uniform(-self.rot_jitter, self.rot_jitter), 1)
            im = cv2.warpAffine(np.ascontiguousarray(im), M, (self.crop, self.crop), flags=cv2.INTER_LINEAR)
            mk = cv2.warpAffine(np.ascontiguousarray(mk), M, (self.crop, self.crop), flags=cv2.INTER_NEAREST)
        if self.domain_aug and rng.random() < 0.5:  # coarser resolution (spaceborne ground-range resolution 0.5-0.8 m)
            f = rng.uniform(1.0, 2.0)
            sm = cv2.resize(np.ascontiguousarray(im), (int(self.crop / f),) * 2, interpolation=cv2.INTER_AREA)
            im = cv2.resize(sm, (self.crop, self.crop), interpolation=cv2.INTER_LINEAR)
        valid = im.max(2, keepdims=True) > 0 if im.ndim == 3 else im > 0
        im = im.astype(np.float32) / 255.0
        if self.domain_aug and rng.random() < 0.3:  # extra speckle-like noise
            im = np.clip(im + rng.normal(0, rng.uniform(0.01, 0.04), im.shape).astype(np.float32), 0, 1) * valid
        if rng.random() < 0.8:
            im = np.clip((im - 0.5) * rng.uniform(0.8, 1.2) + 0.5 + rng.uniform(-0.1, 0.1), 0, 1)
            im = im ** rng.uniform(0.8, 1.25)
        x = ((im - T.MEAN) / T.STD).transpose(2, 0, 1)
        y = np.stack([(mk >> b) & 1 for b in range(3)]).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)), torch.from_numpy(y.copy())


@torch.no_grad()
def predict(models, img, flip180, views):
    """img uint8 TILExTILEx3 (original frame) -> probs float16 (3, TILE*SCALE, TILE*SCALE) in the original frame."""
    if flip180:
        img = img[::-1, ::-1]
    H, W = img.shape[:2]
    h, w = int(round(H * T.SCALE)), int(round(W * T.SCALE))
    im = cv2.resize(np.ascontiguousarray(img), (w, h), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    im = ((im - T.MEAN) / T.STD).transpose(2, 0, 1)
    ph, pw = (h + 31) // 32 * 32, (w + 31) // 32 * 32
    x = np.zeros((3, ph, pw), np.float32)
    x[:, :h, :w] = im
    x = torch.from_numpy(x).cuda()[None]
    vs = {"id": (lambda t: t, lambda t: t), "lr": (lambda t: t.flip(-1), lambda t: t.flip(-1)),
          "ud": (lambda t: t.flip(-2), lambda t: t.flip(-2)),
          "tr": (lambda t: t.transpose(-1, -2), lambda t: t.transpose(-1, -2))}
    acc, n = 0, 0
    for m in models:
        for v in views:
            f, inv = vs[v]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                acc = acc + inv(m(f(x).contiguous(memory_format=torch.channels_last)).float().sigmoid())
            n += 1
    p = (acc / n)[0, :, :h, :w]
    if flip180:
        p = p.flip(-1).flip(-2)
    return p.half().cpu().numpy()


def counts(gt, pred, rule):
    from metric import match_tile
    if rule == "sn6":
        gt = [g for g in gt if g.area >= SN6_MIN_AREA]
        pred = [p for p in pred if p.area >= SN6_MIN_AREA]
    return match_tile(gt, pred)


def pp_worker(args):
    """One tile, many post-processing settings -> [(tp, fp, fn) per setting] under the sn6 rule."""
    prob, kws, gt_wkt = args
    from shapely import wkt as W
    gt = [W.loads(s) for s in gt_wkt]
    prob = prob.astype(np.float32)
    return [counts(gt, T.postprocess(prob, **kw), "sn6") for kw in kws]


def f1d(c):
    tp, fp, fn = (int(v) for v in c)
    p, r = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return dict(f1=round(2 * tp / max(2 * tp + fp + fn, 1), 4), precision=round(p, 4), recall=round(r, 4),
                tp=tp, fp=fp, fn=fn)


def main():
    global T
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/sn2")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--sar", default="/out/sn6_sar", help="output of jobs/prep_sn6_sar.py")
    ap.add_argument("--modality", default="sar", choices=["sar", "optical"])
    ap.add_argument("--run", required=True)
    ap.add_argument("--encoder", default="tu-convnext_base.fb_in22k_ft_in1k")
    ap.add_argument("--init_from", default="", help="checkpoint to start from (optical pretraining) or to evaluate")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--pp", default="", help="fixed watershed thresholds (JSON); default: tune on the tune split")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--bs", type=int, default=12)
    ap.add_argument("--crop", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--scale", type=float, default=1.5, help="internal upsampling of the 0.3 m frame")
    ap.add_argument("--align", type=int, default=1, help="rotate orientation-1 strips by 180 degrees")
    ap.add_argument("--aug", default="lr", choices=["none", "lr", "all"])
    ap.add_argument("--tune_pct", type=int, default=5)
    ap.add_argument("--pol", default="all", choices=["all", "hh", "vv", "any"],
                    help="SAR input: all = HH, (HV+VH)/2, VV; hh / vv = that channel repeated 3x; any = HH or VV at random "
                         "per training sample (one model for HH and VV sensors)")
    ap.add_argument("--eval_pol", default="", help="hh / vv for evaluation when --pol any (default vv)")
    ap.add_argument("--rot_jitter", type=float, default=0.0, help="random rotation (degrees) in training")
    ap.add_argument("--domain_aug", type=int, default=0, help="spaceborne-style resolution loss and noise in training")
    ap.add_argument("--fuse", type=int, default=0, help="also score multi-look fusion (see module docstring)")
    ap.add_argument("--ensemble", default="", help="extra checkpoints (same encoder/align/aug) averaged at inference")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--max_hours", type=float, default=3.0)
    ap.add_argument("--limit", type=int, default=0, help="smoke test: cap tiles per split")
    args = ap.parse_args()
    t_start = time.time()
    root = Path(args.data)
    sys.path.insert(0, str(root / "code"))
    import train_seg as _T  # noqa
    T = _T
    T.SCALE = args.scale
    from shapely import wkt as W
    from shapely.geometry import box
    from shapely.ops import unary_union

    sar = Path(args.sar)
    xds = root / "xds" / "sn6"
    meta = json.loads((sar / "meta.json").read_text())
    labels = json.loads((xds / "labels.json").read_text())
    ids = {s: json.loads((sar / f"{s}.json").read_text()) for s in ("train", "test")}
    align = bool(args.align) and args.modality == "sar"
    flip = lambda i: align and meta[i]["orient"] == 1

    # geographic tune split carved from train
    cell = lambda i: "{}_{}".format(*(int(v // 1000) for v in box(*meta[i]["bounds"]).centroid.coords[0]))
    is_tune = lambda i: int(hashlib.md5((cell(i) + "sn6tune").encode()).hexdigest(), 16) % 100 < args.tune_pct
    tune_ids = [i for i in ids["train"] if is_tune(i)]
    tune_area = unary_union([box(*meta[i]["bounds"]) for i in tune_ids]).buffer(50)
    train_ids = [i for i in ids["train"] if not is_tune(i) and not box(*meta[i]["bounds"]).intersects(tune_area)]
    test_ids = ids["test"]
    if args.limit:
        train_ids, tune_ids, test_ids = train_ids[:args.limit], tune_ids[:args.limit], test_ids[:args.limit]
    log(f"modality {args.modality} align {align} aug {args.aug} scale {args.scale}: train {len(train_ids)}, "
        f"tune {len(tune_ids)} ({len({cell(i) for i in tune_ids})} cells), test {len(test_ids)} "
        f"(dropped {len(ids['train']) - len(train_ids) - len(tune_ids)} train tiles near tune)")

    # images in the 0.3 m frame, original orientation
    if args.modality == "sar":
        arr = {}
        for s in ("train", "test"):
            local = Path("/tmp") / f"sn6_sar_{s}.npy"
            if not local.exists():
                os.system(f"cp {sar / f'{s}.npy'} {local}")
            arr[s] = np.load(local, mmap_mode="r")
            log("loaded", s, arr[s].shape, f"{time.time() - t_start:.0f}s")
        pos = {i: (s, k) for s in ("train", "test") for k, i in enumerate(ids[s])}

        def load_raw(i):
            s, k = pos[i]
            return cv2.resize(np.asarray(arr[s][k]), (TILE, TILE), interpolation=cv2.INTER_CUBIC)
    else:
        def load_raw(i):
            return cv2.cvtColor(cv2.imread(str(xds / "images" / f"{i}.png")), cv2.COLOR_BGR2RGB)
    eval_pol = args.eval_pol or (args.pol if args.pol in ("hh", "vv") else "vv" if args.pol == "any" else "all")

    def load_img(i):  # what the model sees at inference
        im = load_raw(i)
        if args.modality == "sar" and eval_pol != "all":
            c = {"hh": 0, "vv": 2}[eval_pol]
            im = np.repeat(np.ascontiguousarray(im[..., c:c + 1]), 3, axis=2)
        return im

    gt = {i: [W.loads(w) for w in labels[i]] for i in train_ids + tune_ids + test_ids}

    model = T.build_model(args.encoder).cuda().to(memory_format=torch.channels_last)
    if args.init_from:
        model.load_state_dict(torch.load(args.init_from, map_location="cuda"))
        log("loaded", args.init_from)
    out_dir = Path(args.out) / args.run
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.eval_only:
        from multiprocessing import Pool

        with ThreadPoolExecutor(16) as ex:
            imgs = list(ex.map(load_raw, train_ids))
        imgs = [np.ascontiguousarray(im[::-1, ::-1]) if flip(i) else im for i, im in zip(train_ids, imgs)]
        jobs_ = [([rot180(p) for p in gt[i]] if flip(i) else gt[i], (TILE, TILE)) for i in train_ids]
        with Pool(os.cpu_count()) as pool:
            masks = pool.map(T.render_masks, jobs_, chunksize=8)
        masks = [cv2.imencode(".png", m)[1].tobytes() for m in masks]  # ~5 MB raw each at 1.5x; keep RAM low
        log("train set ready", len(imgs), f"{time.time() - t_start:.0f}s")
        ds = SarDS(imgs, masks, args.crop, args.steps * args.bs, args.aug, args.pol if args.modality == "sar" else "all",
                   args.rot_jitter, args.domain_aug)
        dl = torch.utils.data.DataLoader(ds, batch_size=args.bs, num_workers=args.workers, drop_last=True,
                                         pin_memory=True, persistent_workers=True, prefetch_factor=4)
        opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        warm = 500
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
        model.train()
        t0, run_loss = time.time(), 0.0
        for step, (x, y) in enumerate(dl):
            x = x.cuda(non_blocking=True).contiguous(memory_format=torch.channels_last)
            y = y.cuda(non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(x)
            loss = T.loss_fn(logits.float(), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            run_loss += loss.item()
            if (step + 1) % 200 == 0:
                el = time.time() - t0
                log(f"step {step + 1}/{args.steps} loss {run_loss / 200:.4f} lr {sched.get_last_lr()[0]:.2e} "
                    f"{(step + 1) / el:.2f} it/s eta {(args.steps - step - 1) / ((step + 1) / el) / 60:.1f} min")
                run_loss = 0.0
            if (step + 1) % 4000 == 0:
                torch.save(model.state_dict(), out_dir / "model.pt")
            if time.time() - t_start > args.max_hours * 3600:
                log("time budget hit, stopping at step", step + 1)
                break
        del dl, ds, imgs, masks
        torch.save(model.state_dict(), out_dir / "model.pt")
        log("saved checkpoint")

    model.eval()
    views = {"none": ["id"], "lr": ["id", "lr"], "all": ["id", "lr", "ud", "tr"]}[args.aug]

    models = [model]
    for ck in filter(None, args.ensemble.split(",")):
        m = T.build_model(args.encoder).cuda().to(memory_format=torch.channels_last)
        m.load_state_dict(torch.load(ck, map_location="cuda"))
        models.append(m.eval())
        log("ensemble member", ck)

    def infer(id_list, tag):
        probs = {}
        for k, i in enumerate(id_list):
            probs[i] = predict(models, load_img(i), flip(i), views)
            if (k + 1) % 50 == 0:
                log("infer", tag, k + 1, "/", len(id_list), f"{time.time() - t_start:.0f}s")
        return probs

    S = T.SCALE
    big = int(round(TILE * S))

    def fuse(probs):
        """Multi-look fusion: each tile's map becomes the mean of every tile of the same split that covers its pixels
        (other strips over the same ground, aligned by their UTM bounds; their no-data is excluded), restricted to
        the tile's own valid footprint (the labels only cover it). Uses SAR images only, no labels."""
        valid = {i: cv2.resize((load_img(i).max(2) > 0).astype(np.uint8), (big, big),
                               interpolation=cv2.INTER_NEAREST).astype(np.float32) for i in probs}
        out = {}
        for i in probs:
            bi = box(*meta[i]["bounds"])
            acc = np.zeros((3, big, big), np.float32)
            w = np.zeros((big, big), np.float32)
            for j in probs:
                if not bi.intersects(box(*meta[j]["bounds"])):
                    continue
                dx = (meta[j]["bounds"][0] - meta[i]["bounds"][0]) / 0.3 * S
                dy = (meta[i]["bounds"][3] - meta[j]["bounds"][3]) / 0.3 * S
                M = np.float32([[1, 0, dx], [0, 1, dy]])
                vj = cv2.warpAffine(valid[j], M, (big, big), flags=cv2.INTER_NEAREST)
                for c in range(3):
                    acc[c] += cv2.warpAffine(probs[j][c].astype(np.float32), M, (big, big)) * vj
                w += vj
            out[i] = (acc / np.maximum(w, 1e-6) * valid[i]).astype(np.float16)
        return out

    grid = [dict(t_mask=tm, t_seed=ts, min_seed=ms) for tm in (0.3, 0.4, 0.5) for ts in (0.5, 0.6, 0.7, 0.8)
            for ms in (30, 60, 120)]

    def pick_pp(tprobs):
        with ProcessPoolExecutor(min(32, os.cpu_count())) as ex:
            per = list(ex.map(pp_worker, [(tprobs[i], grid, labels[i]) for i in tune_ids], chunksize=2))
        tot = np.array(per).sum(0)  # (n_grid, 3)
        sc = [f1d(c)["f1"] for c in tot]
        for kw, s_ in sorted(zip(grid, sc), key=lambda t: -t[1])[:3]:
            log("tune", kw, s_)
        b = int(np.argmax(sc))
        return grid[b], f1d(tot[b])

    def score_test(probs, pp):
        with ThreadPoolExecutor(16) as ex:
            preds = dict(zip(test_ids, ex.map(lambda i: T.postprocess(probs[i].astype(np.float32), **pp), test_ids)))
        r = {}
        for rule in ("sn6", "harness"):
            groups = defaultdict(lambda: np.zeros(3, np.int64))
            for i in test_ids:
                c = np.array(counts(gt[i], preds[i], rule))
                groups["all"] += c
                groups[f"orient:{meta[i]['orient']}"] += c
            r[rule] = {g: f1d(c) for g, c in sorted(groups.items())}
        return r, preds

    tune_probs = None if args.pp else infer(tune_ids, "tune")
    probs = infer(test_ids, "test")
    res = {"run": args.run, "modality": args.modality, "pol": args.pol, "eval_pol": eval_pol,
           "rot_jitter": args.rot_jitter, "domain_aug": args.domain_aug, "align": align, "aug": args.aug, "scale": args.scale,
           "encoder": args.encoder, "init_from": args.init_from, "ensemble": args.ensemble,
           "steps": 0 if args.eval_only else args.steps, "n_train": len(train_ids), "n_tune": len(tune_ids),
           "n_test": len(test_ids), "variants": {}}
    for var in (["single", "fused"] if args.fuse else ["single"]):
        tp_, te_ = (tune_probs, probs) if var == "single" else (tune_probs and fuse(tune_probs), fuse(probs))
        pp, tsc = (json.loads(args.pp), None) if args.pp else pick_pp(tp_)
        r, preds = score_test(te_, pp)
        res["variants"][var] = dict(postproc=pp, tune_sn6_f1=tsc, **r)
        log("TEST", var, pp, json.dumps({k: r[k]["all"] for k in ("sn6", "harness")}))
        (out_dir / f"test_preds_{var}.json").write_text(json.dumps({i: [p.wkt for p in preds[i]] for i in test_ids}))
        del te_
    main_var = "fused" if args.fuse else "single"
    res.update({k: res["variants"][main_var][k] for k in ("sn6", "harness", "postproc")})
    res["main_variant"] = main_var
    res["wall_minutes"] = round((time.time() - t_start) / 60, 1)
    (out_dir / "results.json").write_text(json.dumps(res, indent=1))
    np.savez_compressed(out_dir / "test_probs_u8.npz", **{
        i: (cv2.resize(np.clip(v.astype(np.float32), 0, 1).transpose(1, 2, 0), (TILE, TILE),
                       interpolation=cv2.INTER_AREA) * 255).round().astype(np.uint8) for i, v in probs.items()})
    log("done", f"{res['wall_minutes']} min")


if __name__ == "__main__":
    main()
