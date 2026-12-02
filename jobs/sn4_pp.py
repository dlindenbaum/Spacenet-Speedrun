"""SN4 post-processing with per-instance features, and per-instance matching against ground truth.

`postprocess_feats` returns the same polygons as train_seg.postprocess (watershed from body-minus-border-minus-contact
seeds), but extracts each instance on its bounding box instead of the whole image (the original loop compared the
full 1800 x 1800 label image once per building), and returns one feature row per polygon for a false-positive
classifier, as cannab's LightGBM stage did in 2019.

Feature columns (FEATS): polygon area (native px), seed size and mask size (internal px), mean/max body probability,
mean border and contact probability, mean body probability in a ring just outside the instance (contrast),
solidity, elongation (min/max side of the minimum-area rectangle), vertex count, touches the tile edge.
"""
import cv2
import numpy as np
from scipy import ndimage

FEATS = ["area", "seed_px", "mask_px", "body_mean", "body_max", "border_mean", "contact_mean", "ring_body_mean",
         "solidity", "elong", "n_vert", "edge"]
MIN_AREA = 20.0  # native px, as metric.MIN_AREA


def postprocess_feats(prob, scale, t_mask=0.5, t_seed=0.6, min_seed=20, min_area=MIN_AREA, eps=1.0):
    """prob: float32 (3, H, W) at internal scale -> (list of shapely Polygons in native px, feature array (n, F))."""
    from shapely.geometry import MultiPolygon, Polygon
    from skimage.segmentation import watershed

    body, border, contact = prob[0], prob[1], prob[2]
    H, W = body.shape
    seed = (body * (1 - border) * (1 - contact)) > t_seed
    n, markers = cv2.connectedComponents(seed.astype(np.uint8), connectivity=4)
    if n <= 1:
        return [], np.zeros((0, len(FEATS)), np.float32)
    sizes = np.bincount(markers.ravel(), minlength=n)
    small = sizes < min_seed
    small[0] = False
    markers[small[markers]] = 0
    mask = (body > t_mask) | (markers > 0)
    lab = watershed(-body, markers, mask=mask)
    polys, rows = [], []
    k3 = np.ones((3, 3), np.uint8)
    for l, sl in enumerate(ndimage.find_objects(lab), 1):
        if sl is None:
            continue
        y0, y1 = max(sl[0].start - 3, 0), min(sl[0].stop + 3, H)
        x0, x1 = max(sl[1].start - 3, 0), min(sl[1].stop + 3, W)
        m = (lab[y0:y1, x0:x1] == l).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea)
        c = cv2.approxPolyDP(c, eps, True)
        if len(c) < 3:
            continue
        pts = c[:, 0, :].astype(np.float64) + 0.5
        pts[:, 0] += x0
        pts[:, 1] += y0
        p = Polygon(pts / scale)
        if not p.is_valid:
            p = p.buffer(0)
            if isinstance(p, MultiPolygon):  # as metric._clean: keep the largest part
                p = max(p.geoms, key=lambda g: g.area)
        if p.is_empty or p.area < min_area:
            continue
        mb = m.astype(bool)
        b = body[y0:y1, x0:x1]
        ring = (cv2.dilate(m, k3, iterations=2) > 0) & ~mb
        hull = p.convex_hull.area
        (_, (rw, rh), _) = cv2.minAreaRect(c)
        bx0, by0, bx1, by1 = p.bounds
        rows.append([p.area, sizes[l], mb.sum(), b[mb].mean(), b[mb].max(), border[y0:y1, x0:x1][mb].mean(),
                     contact[y0:y1, x0:x1][mb].mean(), b[ring].mean() if ring.any() else 0.0,
                     p.area / hull if hull > 0 else 1.0, min(rw, rh) / max(rw, rh, 1e-6), len(c),
                     float(bx0 < 2 or by0 < 2 or bx1 > W / scale - 2 or by1 > H / scale - 2)])
        polys.append(p)
    return polys, np.asarray(rows, np.float32).reshape(-1, len(FEATS))


def match_detail(gt, pred, iou_thr=0.5):
    """gt, pred: cleaned polygon lists. -> (tp flags per pred (bool), best IoU per pred, tp, fp, fn).
    One-to-one greedy matching by IoU, highest first, as metric.match_tile."""
    from shapely.strtree import STRtree

    best = np.zeros(len(pred), np.float32)
    tpf = np.zeros(len(pred), bool)
    if not gt or not pred:
        return tpf, best, 0, len(pred), len(gt)
    tree = STRtree(gt)
    pairs = []
    for i, p in enumerate(pred):
        for j in tree.query(p):
            g = gt[j]
            inter = p.intersection(g).area
            if inter <= 0:
                continue
            iou = inter / (p.area + g.area - inter)
            best[i] = max(best[i], iou)
            if iou >= iou_thr:
                pairs.append((iou, i, j))
    pairs.sort(reverse=True)
    used_p, used_g = set(), set()
    for iou, i, j in pairs:
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        tpf[i] = True
    tp = int(tpf.sum())
    return tpf, best, tp, len(pred) - tp, len(gt) - tp
