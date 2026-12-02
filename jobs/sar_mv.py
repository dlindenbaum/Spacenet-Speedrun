# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "torch>=2.4", "torchvision", "timm>=1.0.9", "segmentation-models-pytorch>=0.4",
#   "opencv-python-headless", "shapely>=2", "scikit-image", "scipy", "numpy", "rasterio", "pyproj", "pyarrow>=15",
#   "geopandas>=1.0",
# ]
# ///
"""Geometry-aware multi-look SAR building model (Las Vegas, Umbra + Capella): footprints and heights.

Pixel averaging of looks from different directions cancels the house signature (README 8d, "Why houses fail"). This
model keeps every look separate and uses the radar geometry explicitly:

  1. per look, the registered ground-frame image (0.5 m, x2 -> 0.25 m inside the network) is rotated so its satellite
     is at the top -- the frame the SN6 / adapted encoder was trained in -- with a 4th input plane cot(incidence)
     (metres of layover per metre of height); a shared ConvNeXt-B encoder (initialised from the adapted single-look
     model) turns it into features at strides 4-32, which are rotated back to the ground frame with a validity mask;
  2. plane sweep over heights: for each hypothesis h in HEIGHTS, each look's features are sampled h * cot(inc) metres
     toward its satellite (where a return from height h appears), and the looks are compared. The per-pixel spread
     across looks (on L2-normalised features) is the cost; a softmax over hypotheses (learnable sharpness) weights
     the per-hypothesis means. Looks agree at the height of the scatterer, so roof returns line up instead of
     cancelling. The expected height under the softmax is a by-product;
  3. the fused features go through the UNet decoder in the ground frame: body / border / contact (watershed, as
     everywhere) plus a height head (metres, supervised with Overture heights where known).
  --heights 0 turns the sweep off (plain masked mean over looks): the control that separates geometry from
  multi-look learning.

Modes:
  export  (CPU) registered ground-frame looks -> /out/sar_vegas/looks/<name>.npy + looks.json
  train   (GPU) Overture labels on train cells only (as jobs/train_sar_vegas.py), test / tune cells blanked
  eval    (GPU) inference over the evaluation area with all looks, thresholds on tune cells, scores on test cells
          (same cells, metric and reference as jobs/sar_vegas_fuse.py), height error on matched buildings
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

cv2.setNumThreads(2)
GX0, GY1, RES = 659000.0, 4003500.0, 0.5
CRS = "EPSG:32611"
CELL = 1000
UP = 2  # 0.5 m -> 0.25 m inside the network
T = None


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


@lru_cache(maxsize=None)
def role_of(cid):
    if int(hashlib.md5(f"{cid}sarvegas".encode()).hexdigest(), 16) % 2 == 1:
        return "test"
    return "tune" if int(hashlib.md5(f"{cid}sarvegas-tune".encode()).hexdigest(), 16) % 4 == 0 else "train"


# ============================================================== model
def build(encoder, init, heights, device):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F_
    sys.path.insert(0, "/sn2/code")
    import train_seg as TS

    base = TS.build_model(encoder)
    if init:
        base.load_state_dict(torch.load(init, map_location="cpu"))
    base = TS.widen_input(base, 4)

    class MV(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder, self.decoder, self.seg = base.encoder, base.decoder, base.segmentation_head
            self.height_head = nn.Conv2d(16, 1, 3, padding=1)
            self.register_buffer("hs", torch.tensor(heights if heights else [0.0], dtype=torch.float32))
            self.gamma = nn.Parameter(torch.full((4,), 4.0))  # sweep sharpness per level
            self.sweep = bool(heights)

        @staticmethod
        def rot(x, deg, inverse=False):
            """Rotate square maps so a direction at bearing `deg` (clockwise from up) points up (or back)."""
            a = torch.deg2rad(deg)
            c, s = torch.cos(a), torch.sin(a)
            if inverse:
                th = torch.stack([torch.stack([c, s, 0 * c], -1), torch.stack([-s, c, 0 * c], -1)], -2)
            else:
                th = torch.stack([torch.stack([c, -s, 0 * c], -1), torch.stack([s, c, 0 * c], -1)], -2)
            g = F_.affine_grid(th, list(x.shape), align_corners=False)
            return F_.grid_sample(x, g, mode="bilinear", padding_mode="zeros", align_corners=False)

        @staticmethod
        def shift(x, dx, dy):
            """out(p) = x(p + (dx, dy)) in pixels; dx, dy tensors (N,)."""
            N, _, h, w = x.shape
            th = torch.zeros(N, 2, 3, device=x.device, dtype=x.dtype)
            th[:, 0, 0] = 1
            th[:, 1, 1] = 1
            th[:, 0, 2] = 2 * dx / w
            th[:, 1, 2] = 2 * dy / h
            g = F_.affine_grid(th, list(x.shape), align_corners=False)
            return F_.grid_sample(x, g, mode="bilinear", padding_mode="zeros", align_corners=False)

        def forward(self, x, valid, az, cot):
            """x (B,K,4,H,W) ground frame (image normalised + cot plane); valid (B,K,1,H,W); az, cot (B,K).
            Returns seg logits (B,3,H,W), height (B,1,H,W) metres, sweep height (B,1,H/4,W/4)."""
            B, K, C, H, W = x.shape
            xf, vf = x.reshape(B * K, C, H, W), valid.reshape(B * K, 1, H, W)
            azf, cotf = az.reshape(-1), cot.reshape(-1)
            feats = self.encoder(self.rot(xf * vf, azf))
            fused, sweep_h = [], None
            for li, f in enumerate(feats[2:]):
                s = H // f.shape[-1]
                fb = self.rot(f, azf, inverse=True)
                vd = F_.interpolate(vf, size=f.shape[-2:], mode="area")
                mb = (self.rot(self.rot(vd, azf), azf, inverse=True) > 0.95).to(f.dtype)  # corners lost both ways
                ux, uy = torch.sin(torch.deg2rad(azf)), -torch.cos(torch.deg2rad(azf))  # toward the satellite, px
                means, costs = [], []
                for h in self.hs:
                    d = h * cotf / (RES / UP * s)  # pixels at this level
                    if float(h) == 0.0:
                        fs, ms = fb, mb
                    else:
                        fs, ms = self.shift(fb, d * ux, d * uy), (self.shift(mb, d * ux, d * uy) > 0.95).to(f.dtype)
                    fs = fs.reshape(B, K, *fs.shape[1:])
                    ms = ms.reshape(B, K, 1, *ms.shape[-2:])
                    n = ms.sum(1).clamp(min=1)
                    mean = (fs * ms).sum(1) / n
                    if self.sweep and len(self.hs) > 1:
                        z = fs / (fs.norm(dim=2, keepdim=True) + 1e-4)
                        zm = (z * ms).sum(1) / n
                        var = (((z - zm[:, None]) ** 2) * ms).sum(1).sum(1, keepdim=True) / n
                        costs.append(var + (ms.sum(1) < 2).to(f.dtype) * 2.0)
                    means.append(mean)
                if len(means) == 1:
                    fused.append(means[0])
                    continue
                w = torch.softmax(-self.gamma[li] * torch.cat(costs, 1), 1)  # (B,D,h,w)
                fused.append(sum(w[:, i:i + 1] * means[i] for i in range(len(means))))
                if li == 0:
                    sweep_h = (w * self.hs[None, :, None, None]).sum(1, keepdim=True)
            dummy0 = torch.zeros(B, 1, H, W, device=x.device, dtype=fused[0].dtype)
            dummy1 = torch.zeros(B, 0, H // 2, W // 2, device=x.device, dtype=fused[0].dtype)
            dec = self.decoder([dummy0, dummy1] + fused)
            return self.seg(dec), F_.relu(self.height_head(dec)) * 10.0, sweep_h

    return MV().to(device), TS


# ============================================================== data
def load_meta(args):
    cols = {c["name"]: c for c in json.loads(Path(args.collects).read_text())}
    reg = json.loads(Path(args.registration).read_text())
    return cols, reg


def cmd_export(args):
    sys.path.insert(0, "/sn2/code")
    import sar_vegas_fuse as FU
    cols, reg = load_meta(args)
    out = Path(args.looks)
    out.mkdir(parents=True, exist_ok=True)
    dem10 = FU.dem_grid((26000, 26000), args.dem)
    meta = {}
    for n in sorted(reg):
        if "excluded" in reg[n] or not (Path(args.probs) / f"{n}.tif").exists():
            continue
        prob, img, off = FU.read_collect(Path(args.probs) / f"{n}.tif")
        rg = reg[n]
        sh = (rg["residual_shift_m"][0] / RES, rg["residual_shift_m"][1] / RES)
        io, _ = FU.ortho(img, off, cols[n], dem10, h_ref=rg.get("h_ref"), shift=sh, interp=cv2.INTER_LINEAR)
        io = io.astype(np.uint8)
        np.save(Path("/tmp") / f"{n}.npy", io)
        os.system(f"cp /tmp/{n}.npy {out / (n + '.npy')} && rm /tmp/{n}.npy")
        c = cols[n]
        meta[n] = dict(r0=off[0], c0=off[1], h=io.shape[0], w=io.shape[1], az=c["sat_az"], inc=c["incidence"],
                       sensor=c["sensor"], pol=c["pol"], date=c["date"])
        log("exported", n, io.shape)
    (out / "looks.json").write_text(json.dumps(meta, indent=1))


class Stack:
    """All registered looks in RAM (uint8), indexed on the global 0.5 m grid."""

    def __init__(self, looks_dir, names=None):
        self.meta = json.loads((Path(looks_dir) / "looks.json").read_text())
        self.names = [n for n in self.meta if names is None or n in names]
        self.img = {}
        for n in self.names:
            p = Path("/tmp/looks") / f"{n}.npy"
            p.parent.mkdir(exist_ok=True)
            if not p.exists():
                os.system(f"cp {Path(looks_dir) / (n + '.npy')} {p}")
            self.img[n] = np.load(p)
        log("stack", len(self.names), "looks", sum(a.nbytes for a in self.img.values()) / 1e9, "GB")

    def covering(self, r, c, half):
        out = []
        for n in self.names:
            m = self.meta[n]
            rr, cc = r - m["r0"], c - m["c0"]
            if half <= rr < m["h"] - half and half <= cc < m["w"] - half and self.img[n][rr, cc] > 0:
                out.append(n)
        return out

    def crop(self, n, r, c, size):
        m = self.meta[n]
        rr, cc = r - m["r0"] - size // 2, c - m["c0"] - size // 2
        a = np.zeros((size, size), np.uint8)
        y0, x0 = max(0, rr), max(0, cc)
        y1, x1 = min(m["h"], rr + size), min(m["w"], cc + size)
        if y1 > y0 and x1 > x0:
            a[y0 - rr:y1 - rr, x0 - cc:x1 - cc] = self.img[n][y0:y1, x0:x1]
        return a


def rasterize_labels(overture, shape, origin):
    """Full-grid label rasters: bits body/border/contact (uint8) and height in decimetres (int16, -1 unknown)."""
    import pyarrow.parquet as pq
    from pyproj import Transformer
    from shapely import wkt
    from shapely.ops import transform
    tr = Transformer.from_crs(4326, 32611, always_xy=True).transform
    t = pq.read_table(overture, columns=["wkt", "height"]).to_pydict()
    H, W = shape
    body = np.zeros((H, W), np.uint8)
    border = np.zeros((H, W), np.uint8)
    count = np.zeros((H, W), np.uint8)
    hgt = np.zeros((H, W), np.int16)
    k3 = np.ones((3, 3), np.uint8)
    for s, h in zip(t["wkt"], t["height"]):
        g = transform(tr, wkt.loads(s))
        for p in (g.geoms if hasattr(g, "geoms") else [g]):
            xy = np.asarray(p.exterior.coords)[:, :2]
            px = np.stack([(xy[:, 0] - GX0) / RES - origin[1], (GY1 - xy[:, 1]) / RES - origin[0]], 1)
            x0, y0 = int(px[:, 0].min()) - 4, int(px[:, 1].min()) - 4
            x1, y1 = int(px[:, 0].max()) + 5, int(px[:, 1].max()) + 5
            if x1 <= 0 or y1 <= 0 or x0 >= W or y0 >= H:
                continue
            x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
            m = np.zeros((y1 - y0, x1 - x0), np.uint8)
            cv2.fillPoly(m, [(px - [x0, y0]).round().astype(np.int32)], 1)
            if not m.any():
                continue
            body[y0:y1, x0:x1] |= m
            border[y0:y1, x0:x1] |= m - cv2.erode(m, k3, iterations=1)
            count[y0:y1, x0:x1] += cv2.dilate(m, k3, iterations=2)
            hv = -1 if h is None or not np.isfinite(h) else int(round(min(h, 300) * 10))
            hgt[y0:y1, x0:x1][m > 0] = hv
    contact = ((count > 1) & (body == 0)) | ((count > 1) & (border > 0))
    return body | (border << 1) | (contact.astype(np.uint8) << 2), hgt


def roles_grid(shape, origin, buf=100):
    """Per-pixel role on a coarse 20 px grid: 0 train (incl. 50 m buffer rule), 1 tune, 2 test."""
    H, W = shape
    g = np.zeros((H // 20 + 1, W // 20 + 1), np.uint8)
    code = {"train": 0, "tune": 1, "test": 2}
    for i in range(g.shape[0]):
        for j in range(g.shape[1]):
            r, c = i * 20, j * 20
            rl = {role_of(int((r + a) // CELL) * 1000 + int((c + b) // CELL)) for a in (-buf, 0, buf) for b in (-buf, 0, buf)}
            g[i, j] = 0 if rl == {"train"} else (2 if role_of(int(r // CELL) * 1000 + int(c // CELL)) == "test" else 1)
    return g


def make_input(stack, names, r, c, size, flip_k=0, flip_lr=False, device="cpu"):
    """Crop K looks at the global pixel (r, c): (K,4,S,S) float, valid (K,1,S,S), az (K,), cot (K,).
    rot90 / flip augmentation is applied to the ground frame and to the azimuths."""
    import torch
    ims, vs, azs, cots = [], [], [], []
    for n in names:
        a = stack.crop(n, r, c, size)
        if flip_lr:
            a = a[:, ::-1]
        a = np.rot90(a, flip_k)
        m = stack.meta[n]
        az = m["az"]
        if flip_lr:
            az = -az
        az = (az - 90 * flip_k) % 360
        ims.append(np.ascontiguousarray(a))
        azs.append(az)
        cots.append(1 / math.tan(math.radians(m["inc"])))
    im = torch.from_numpy(np.stack(ims)).float().to(device)[:, None] / 255.0
    v = (im > 0).float()
    im = torch.nn.functional.interpolate(im, scale_factor=UP, mode="bilinear", align_corners=False)
    v = (torch.nn.functional.interpolate(v, scale_factor=UP, mode="nearest") > 0.5).float()
    mean, std = torch.tensor(T.MEAN, device=device)[None, :, None, None], torch.tensor(T.STD, device=device)[None, :, None, None]
    x3 = (im.repeat(1, 3, 1, 1) - mean) / std
    cot = torch.tensor(cots, device=device, dtype=torch.float32)
    xc = (cot - 1.3)[:, None, None, None].expand(-1, 1, *x3.shape[-2:])
    return torch.cat([x3, xc], 1) * v, v, torch.tensor(azs, device=device, dtype=torch.float32), cot


# ============================================================== train
def masked_seg_loss(logits, y, m):
    import torch
    import torch.nn.functional as F_
    w = torch.tensor([1.0, 0.5, 2.0], device=y.device)[None, :, None, None]
    bce = (F_.binary_cross_entropy_with_logits(logits, y, reduction="none") * w * m).sum() / (m.sum() * 3 + 1)
    p = torch.sigmoid(logits) * m
    yy = y * m
    inter = (p * yy).sum((0, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((0, 2, 3)) + yy.sum((0, 2, 3)) + 1)
    return bce + (dice * torch.tensor([1.0, 0.5, 0.5], device=y.device)).sum() / 2


def cmd_train(args):
    global T
    import torch
    import torch.nn.functional as F_
    t0 = time.time()
    heights = [float(h) for h in args.heights.split(",")] if args.heights and args.heights != "0" else []
    model, T = build(args.encoder, args.init_from, heights, "cuda")
    T.SCALE = 1.0
    stack = Stack(args.looks)
    G0 = tuple(args.grid_origin)
    H, W = args.grid_shape
    lab, hgt = rasterize_labels(args.overture, (H, W), G0)
    roles = roles_grid((H, W), G0)
    log("labels", int((lab & 1).sum()), "building px; roles", np.bincount(roles.ravel()), f"{time.time() - t0:.0f}s")
    # blank non-train ground in the looks (inputs never show test or tune ground in training)
    role_full = cv2.resize(roles, (W, H), interpolation=cv2.INTER_NEAREST)
    for n in stack.names:
        m = stack.meta[n]
        r0, c0 = m["r0"] - G0[0], m["c0"] - G0[1]
        sub = role_full[max(0, r0):r0 + m["h"], max(0, c0):c0 + m["w"]]
        a = stack.img[n][max(0, -r0):max(0, -r0) + sub.shape[0], max(0, -c0):max(0, -c0) + sub.shape[1]]
        a[sub != 0] = 0
    # candidate centres: train ground seen by >= K_min looks
    S = args.crop // UP  # crop in 0.5 m px
    cand = []
    for i in range(0, H, 40):
        for j in range(0, W, 40):
            if roles[i // 20, j // 20] == 0:
                cov = stack.covering(i + G0[0], j + G0[1], S // 2)
                if len(cov) >= args.k_min:
                    cand.append((i, j, cov))
    log("training centres", len(cand))
    opt = torch.optim.AdamW([p for p in model.parameters()], lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1, (s + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
    rng = np.random.default_rng(0)
    model.train()
    run = np.zeros(3)
    for step in range(args.steps):
        K = int(rng.integers(args.k_min, args.k_max + 1))
        xs, vs, azs, cots, ys, ms, hs = [], [], [], [], [], [], []
        for b in range(args.bs):
            i, j, cov = cand[rng.integers(len(cand))]
            i += int(rng.integers(-20, 21))
            j += int(rng.integers(-20, 21))
            names = list(rng.choice(cov, size=min(K, len(cov)), replace=False))
            while len(names) < K:
                names.append(names[len(names) % len(cov)])
            fk, fl = int(rng.integers(4)), bool(rng.random() < 0.5)
            x, v, az, cot = make_input(stack, names, i + G0[0], j + G0[1], S, fk, fl, "cuda")
            y0, x0 = i - S // 2, j - S // 2
            yl = np.zeros((S, S), np.uint8)
            hl = np.full((S, S), -1, np.int16)
            rm = np.ones((S, S), np.uint8)
            ya, yb, xa, xb = max(0, y0), min(H, y0 + S), max(0, x0), min(W, x0 + S)
            yl[ya - y0:yb - y0, xa - x0:xb - x0] = lab[ya:yb, xa:xb]
            hl[ya - y0:yb - y0, xa - x0:xb - x0] = hgt[ya:yb, xa:xb]
            rm[ya - y0:yb - y0, xa - x0:xb - x0] = role_full[ya:yb, xa:xb]
            aug = lambda a: np.ascontiguousarray(np.rot90(a[:, ::-1] if fl else a, fk))
            yl, hl, rm = aug(yl), aug(hl), aug(rm)
            xs.append(x)
            vs.append(v)
            azs.append(az)
            cots.append(cot)
            ys.append(np.stack([(yl >> k) & 1 for k in range(3)]))
            hs.append(hl)
            ms.append(rm == 0)
        x, v = torch.stack(xs), torch.stack(vs)
        az, cot = torch.stack(azs), torch.stack(cots)
        up = lambda a, mode: F_.interpolate(torch.from_numpy(np.stack(a)).float().cuda()[:, None] if a[0].ndim == 2 else
                                            torch.from_numpy(np.stack(a)).float().cuda(), scale_factor=UP, mode=mode)
        y = up(ys, "nearest")
        hl = up(hs, "nearest")
        m = up(ms, "nearest") * (v.sum(1) > 0).float()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            seg, hp, _ = model(x, v, az, cot)
        seg, hp = seg.float(), hp.float()
        l_seg = masked_seg_loss(seg, y, m)
        known = (hl > 0).float() * m
        bg = (hl == 0).float() * m
        l_h = ((hp - hl / 10.0).abs() / 10.0 * known).sum() / (known.sum() + 1) + 0.1 * ((hp / 10.0) * bg).sum() / (bg.sum() + 1)
        loss = l_seg + args.w_height * l_h
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        run += [loss.item(), l_seg.item(), l_h.item()]
        if (step + 1) % 100 == 0:
            g = [round(float(v_), 2) for v_ in model.gamma.detach().cpu()]
            log(f"step {step + 1}/{args.steps} loss {run[0] / 100:.4f} seg {run[1] / 100:.4f} height {run[2] / 100:.4f} "
                f"gamma {g} {(step + 1) / (time.time() - t0):.2f} it/s")
            run[:] = 0
        if time.time() - t0 > args.max_hours * 3600:
            log("time budget hit at step", step + 1)
            break
    out = Path(args.out) / args.run
    out.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out / "model.pt")
    (out / "config.json").write_text(json.dumps(dict(vars(args), heights_used=heights, minutes=round((time.time() - t0) / 60, 1))))
    log("saved", out, f"{(time.time() - t0) / 60:.1f} min")


# ============================================================== eval
def cmd_eval(args):
    global T
    import torch
    import torch.nn.functional as F_
    from concurrent.futures import ProcessPoolExecutor
    sys.path.insert(0, "/sn2/code")
    import sar_vegas_fuse as FU
    t0 = time.time()
    cfg = json.loads((Path(args.out) / args.run / "config.json").read_text())
    heights = cfg["heights_used"]
    model, T = build(cfg["encoder"], "", heights, "cuda")
    model.load_state_dict(torch.load(Path(args.out) / args.run / "model.pt", map_location="cuda"))
    model.eval()
    T.SCALE = 1.0
    names = None if not args.names else args.names.split(",")
    stack = Stack(args.looks, names)
    G0 = tuple(args.grid_origin)
    H, W = args.grid_shape
    roles = roles_grid((H, W), G0)
    role_full = cv2.resize(roles, (W, H), interpolation=cv2.INTER_NEAREST)
    # evaluation area as in the fusion job: ground seen by >= 90 % of the Umbra looks, outside the registration band
    cnt = np.zeros((H, W), np.uint8)
    for n in stack.names:
        if stack.meta[n]["sensor"] != "umbra":
            continue
        m = stack.meta[n]
        r0, c0 = m["r0"] - G0[0], m["c0"] - G0[1]
        cnt[r0:r0 + m["h"], c0:c0 + m["w"]] += stack.img[n] > 0
    n_umb = sum(stack.meta[n]["sensor"] == "umbra" for n in stack.names)
    r0b, c0b, r1b, c1b = FU.ll_box_to_px(FU.REGIONS["tune"])
    reg_band = np.zeros((H, W), bool)
    reg_band[max(0, r0b - G0[0]):r1b - G0[0], max(0, c0b - G0[1]):c1b - G0[1]] = True
    evalm = (cnt >= math.ceil(0.9 * n_umb)) & ~reg_band
    ys, xs = np.where(evalm)
    y0, x0, y1, x1 = ys.min(), xs.min(), ys.max() + 1, xs.max() + 1
    log("eval area", round(evalm.sum() * RES * RES / 1e6, 2), "km2, bbox", (y0, x0, y1, x1))
    # sliding windows over the bbox
    S, CORE = args.win, args.win - 2 * args.margin
    prob = np.zeros((3, y1 - y0, x1 - x0), np.uint8)
    hmap = np.zeros((y1 - y0, x1 - x0), np.uint8)  # metres, capped 255
    nwin = 0
    for wy in range(y0, y1, CORE):
        for wx in range(x0, x1, CORE):
            cy, cx = wy + CORE // 2, wx + CORE // 2
            if not evalm[wy:wy + CORE, wx:wx + CORE].any():
                continue
            cov = stack.covering(cy + G0[0], cx + G0[1], 0)
            if args.k_eval:
                cov = cov[:args.k_eval]
            if not cov:
                continue
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                x, v, az, cot = make_input(stack, cov, cy + G0[0], cx + G0[1], S, 0, False, "cuda")
                seg, hp, _ = model(x[None], v[None], az[None], cot[None])
            p = torch.sigmoid(seg.float())[0]
            p = F_.interpolate(p[None], scale_factor=1 / UP, mode="area")[0].cpu().numpy()
            hh = F_.interpolate(hp.float(), scale_factor=1 / UP, mode="area")[0, 0].cpu().numpy()
            m0 = args.margin
            ty, tx = wy - y0, wx - x0
            hgt_, wid_ = min(CORE, (y1 - y0) - ty), min(CORE, (x1 - x0) - tx)
            prob[:, ty:ty + hgt_, tx:tx + wid_] = (np.clip(p[:, m0:m0 + hgt_, m0:m0 + wid_], 0, 1) * 255).astype(np.uint8)
            hmap[ty:ty + hgt_, tx:tx + wid_] = np.clip(hh[m0:m0 + hgt_, m0:m0 + wid_], 0, 255).astype(np.uint8)
            nwin += 1
            if nwin % 50 == 0:
                log("windows", nwin, f"{time.time() - t0:.0f}s")
    log("inference done", nwin, "windows")
    od = Path(args.out) / args.run / (args.tag or "eval")
    od.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(od / "prob_height.npz", prob=prob, height=hmap, origin=np.array([G0[0] + y0, G0[1] + x0]))

    # ---- scoring (same as jobs/sar_vegas_fuse.py)
    gt_all, gt_h = FU.overture_polys(args.overture)
    E = evalm[y0:y1, x0:x1]
    off = (G0[0] + y0, G0[1] + x0)

    def locate(polys):
        cy = np.array([p.centroid.y for p in polys])
        cx = np.array([p.centroid.x for p in polys])
        return (np.clip(((GY1 - cy) / RES).astype(int) - off[0], 0, E.shape[0] - 1),
                np.clip(((cx - GX0) / RES).astype(int) - off[1], 0, E.shape[1] - 1))

    gtk = [(g, h) for g, h in zip(gt_all, gt_h) if g.area >= 20]
    gr, gc = locate([g for g, _ in gtk])
    ine = E[gr, gc]
    gt_e = [gtk[i][0] for i in np.where(ine)[0]]
    gt_he = np.array([gtk[i][1] if gtk[i][1] is not None else np.nan for i in np.where(ine)[0]], np.float32)
    gt_area = np.array([g.area for g in gt_e])
    # cell ids in the fusion job's frame (rows / cols relative to G0)
    gcell = ((gr[ine] + y0) // CELL) * 1000 + (gc[ine] + x0) // CELL
    num = {}
    for cid, a in zip(gcell, gt_area):
        num.setdefault(cid, []).append(a)
    stratum = lambda cid: "residential" if len(num.get(cid, [])) >= 10 and np.median(num[cid]) < 300 else (
        "large-building" if cid in num else "no buildings")
    role = np.array([role_of(int(c)) for c in gcell])
    gstr = np.array([stratum(c) for c in gcell])
    pool = ProcessPoolExecutor(10)

    def evaluate(polys):
        polys = [p for p in polys if p.area >= 20]
        gh, ph = FU.match_detail(gt_e, polys)
        pr, pc = locate(polys) if polys else (np.zeros(0, int), np.zeros(0, int))
        pcell = ((pr + y0) // CELL) * 1000 + (pc + x0) // CELL
        prole = np.array([role_of(int(c)) for c in pcell])
        pstr = np.array([stratum(c) for c in pcell])
        res = {}
        for name, gs, ps in [("tune", role == "tune", prole == "tune"), ("test", role == "test", prole == "test")] + [
                (f"test:{s}", (role == "test") & (gstr == s), (prole == "test") & (pstr == s)) for s in ("residential", "large-building")]:
            res[name] = FU.f1c(gh[gs].sum(), (~ph[ps]).sum() if len(ph) else 0, (~gh[gs]).sum())
        t = role == "test"
        bins = [(20, 100), (100, 300), (300, 1000), (1000, 5000), (5000, 1e9)]
        res["test_recall_by_area_m2"] = {f"{a}-{b}": [round(float(gh[t & (gt_area >= a) & (gt_area < b)].mean()), 3)
                                         if (t & (gt_area >= a) & (gt_area < b)).any() else None,
                                         int((t & (gt_area >= a) & (gt_area < b)).sum())] for a, b in bins}
        return res, gh, ph, polys

    best, bestf = None, -1
    for kw in FU.PP_GRID:
        polys = [p for p, _ in FU.polygonize(prob.astype(np.float32) / 255, off, kw, pool, mask=E)]
        r = evaluate(polys)[0]["tune"]
        log("tune", kw, r["f1"])
        if r["f1"] > bestf:
            best, bestf = kw, r["f1"]
    polys = [p for p, _ in FU.polygonize(prob.astype(np.float32) / 255, off, best, pool, mask=E)]
    res, gh, ph, polys = evaluate(polys)
    # heights of matched test buildings: median predicted height inside each predicted polygon vs Overture
    herr = []
    for i in np.where(gh & (role == "test") & np.isfinite(gt_he))[0]:
        g = gt_e[i]
        xy = np.asarray(g.exterior.coords)[:, :2]
        px = np.stack([(xy[:, 0] - GX0) / RES - off[1], (GY1 - xy[:, 1]) / RES - off[0]], 1)
        m = np.zeros(hmap.shape, np.uint8)
        cv2.fillPoly(m, [px.round().astype(np.int32)], 1)
        if m.any():
            herr.append((float(np.median(hmap[m > 0])), float(gt_he[i])))
    he = np.array(herr) if herr else np.zeros((0, 2))
    res["height"] = dict(n=len(he), mae_m=round(float(np.abs(he[:, 0] - he[:, 1]).mean()), 2) if len(he) else None,
                         median_abs_err_m=round(float(np.median(np.abs(he[:, 0] - he[:, 1]))), 2) if len(he) else None,
                         baseline_mae_constant_median_m=round(float(np.abs(np.median(he[:, 1]) - he[:, 1]).mean()), 2) if len(he) else None,
                         corr=round(float(np.corrcoef(he[:, 0], he[:, 1])[0, 1]), 3) if len(he) > 2 else None)
    res.update(postproc=best, run=args.run, heights=heights, looks=len(stack.names), k_eval=args.k_eval, windows=nwin,
               minutes=round((time.time() - t0) / 60, 1))
    log("TEST", json.dumps({k: res[k] for k in ("test", "test:residential", "test:large-building", "height")}))
    (od / "results.json").write_text(json.dumps(res, indent=1))
    # footprints with heights (LoD1) for the evaluation area
    import geopandas as gpd
    rows = []
    for p in polys:
        xy = np.asarray(p.exterior.coords)[:, :2]
        px = np.stack([(xy[:, 0] - GX0) / RES - off[1], (GY1 - xy[:, 1]) / RES - off[0]], 1)
        m = np.zeros(hmap.shape, np.uint8)
        cv2.fillPoly(m, [px.round().astype(np.int32)], 1)
        rows.append(float(np.median(hmap[m > 0])) if m.any() else 0.0)
    gdf = gpd.GeoDataFrame({"height_m": np.array(rows, np.float32)}, geometry=list(polys), crs=CRS).to_crs(4326)
    gdf.to_parquet(od / "footprints_lod1.parquet", write_covering_bbox=True, schema_version="1.1.0")
    log("done", f"{(time.time() - t0) / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["export", "train", "eval"])
    ap.add_argument("--probs", default="/out/sar_vegas/probs_ft")
    ap.add_argument("--collects", default="/out/sar_vegas/collects.json")
    ap.add_argument("--registration", default="/out/sar_vegas/fused_ft/registration.json")
    ap.add_argument("--overture", default="/out/sar_vegas/overture_vegas_sar_area.parquet")
    ap.add_argument("--dem", default="https://copernicus-dem-30m.s3.amazonaws.com/Copernicus_DSM_COG_10_N36_00_W116_00_DEM/"
                                     "Copernicus_DSM_COG_10_N36_00_W116_00_DEM.tif")
    ap.add_argument("--looks", default="/out/sar_vegas/looks")
    ap.add_argument("--out", default="/out")
    ap.add_argument("--run", default="sar_mv_sweep")
    ap.add_argument("--tag", default="")
    ap.add_argument("--encoder", default="tu-convnext_base.fb_in22k_ft_in1k")
    ap.add_argument("--init_from", default="/out/sarvegas_ft/model.pt")
    ap.add_argument("--heights", default="0,3,6,10,15,25,40", help="sweep hypotheses (m); '0' = no sweep (control)")
    ap.add_argument("--grid_origin", type=int, nargs=2, default=[1735, 2986])
    ap.add_argument("--grid_shape", type=int, nargs=2, default=[19459, 17371])
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=4)
    ap.add_argument("--crop", type=int, default=512, help="network input px (0.25 m)")
    ap.add_argument("--k_min", type=int, default=4)
    ap.add_argument("--k_max", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--w_height", type=float, default=0.5)
    ap.add_argument("--max_hours", type=float, default=2.5)
    ap.add_argument("--win", type=int, default=512, help="eval window in 0.5 m px")
    ap.add_argument("--margin", type=int, default=64)
    ap.add_argument("--k_eval", type=int, default=0, help="0 = all looks covering a window")
    ap.add_argument("--names", default="")
    args = ap.parse_args()
    {"export": cmd_export, "train": cmd_train, "eval": cmd_eval}[args.mode](args)


if __name__ == "__main__":
    main()
