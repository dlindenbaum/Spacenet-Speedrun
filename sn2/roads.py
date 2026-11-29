"""Road masks and mask -> road graph extraction for SpaceNet 3.

* `render_roads`: centre-line linestrings (tile pixels) -> binary mask, lines drawn `width_m` metres wide.
* `mask_to_lines`: road probability -> threshold -> skeleton -> graph (junction clusters merged, spurs pruned,
  dead ends bridged to nearby roads) -> linestrings in tile pixels, ready for `apls.apls`.
"""
from __future__ import annotations

import cv2
import numpy as np
from shapely.geometry import LineString

K8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def render_roads(lines, hw, scale=1.0, width_px=13):
    """lines: list of [(x, y), ...] in tile pixels -> uint8 mask of shape hw (already scaled) with lines
    `width_px` (in mask pixels) wide."""
    m = np.zeros(hw, np.uint8)
    for ln in lines:
        pts = (np.asarray(ln, np.float64)[:, :2] * scale * 4).round().astype(np.int32)  # 2 bits sub-pixel
        if len(pts) >= 2:
            cv2.polylines(m, [pts], False, 1, thickness=int(width_px), lineType=cv2.LINE_8, shift=2)
    return m


def _skeleton(binary):
    from skimage.morphology import skeletonize

    return skeletonize(binary.astype(bool))


def skeleton_graph(sk):
    """Skeleton (bool HxW) -> (node_xy {id: (x, y)}, edges [(u, v, [(x, y), ...])]) with 8-connectivity."""
    H, W = sk.shape
    ys, xs = np.nonzero(sk)
    if len(ys) == 0:
        return {}, []
    pad = np.pad(sk, 1).astype(np.uint8)
    nb = sum(np.roll(np.roll(pad, dy, 0), dx, 1) for dy, dx in K8)[1:-1, 1:-1]
    nodepx = sk & (nb != 2)
    n_lab, lab = cv2.connectedComponents(nodepx.astype(np.uint8), connectivity=8)
    node_xy = {}
    for k in range(1, n_lab):
        yy, xx = np.nonzero(lab == k)
        node_xy[k] = (float(xx.mean()), float(yy.mean()))
    visited = np.zeros_like(sk, bool)
    edges = []

    def nbrs(y, x):
        for dy, dx in K8:
            yy, xx = y + dy, x + dx
            if 0 <= yy < H and 0 <= xx < W and sk[yy, xx]:
                yield yy, xx

    def trace(start_node, y, x, prev):
        path = []
        while True:
            if lab[y, x] > 0:
                return lab[y, x], path
            visited[y, x] = True
            path.append((float(x), float(y)))
            nxt = None
            for yy, xx in nbrs(y, x):
                if (yy, xx) == prev:
                    continue
                if lab[yy, xx] > 0 and not (lab[yy, xx] == start_node and len(path) < 2):
                    nxt = (yy, xx)
                    break
                if lab[yy, xx] == 0 and not visited[yy, xx]:
                    nxt = (yy, xx)
            if nxt is None:
                return None, path
            prev, (y, x) = (y, x), nxt

    seen_direct = set()
    for y, x in zip(*np.nonzero(nodepx)):
        u = lab[y, x]
        for yy, xx in nbrs(y, x):
            v = lab[yy, xx]
            if v > 0:
                if v != u and (min(u, v), max(u, v)) not in seen_direct:
                    seen_direct.add((min(u, v), max(u, v)))
                    edges.append((u, v, []))
                continue
            if visited[yy, xx]:
                continue
            end, path = trace(u, yy, xx, (y, x))
            if end is not None:
                edges.append((u, end, path))
            elif path:  # dangling (should not happen: ends are nodes)
                k = max(node_xy) + 1 if node_xy else 1
                node_xy[k] = path[-1]
                edges.append((u, k, path[:-1]))
    # cycles without any node pixel
    for y, x in zip(*np.nonzero(sk & ~visited & (lab == 0))):
        if visited[y, x]:
            continue
        k = max(node_xy) + 1 if node_xy else 1
        node_xy[k] = (float(x), float(y))
        visited[y, x] = True
        path = []
        prev, cur = (y, x), next(nbrs(y, x), None)
        while cur is not None and not visited[cur]:
            visited[cur] = True
            path.append((float(cur[1]), float(cur[0])))
            nxt = next((p for p in nbrs(*cur) if p != prev and not visited[p]), None)
            prev, cur = cur, nxt
        if len(path) > 2:
            edges.append((k, k, path))
    return node_xy, edges


def mask_to_lines(prob, thr=0.5, spur_px=20, bridge_px=0, min_len_px=20, simplify_px=1.5, close_px=3,
                  thr_hi=None, bridge_p=0.0, bridge_angle=60.0, border_px=0,
                  end_prob=None, end_thr=0.3, end_r=14, spur_unconf_px=60, snap_ends=True):
    """Road probability (HxW float, tile pixels) -> list of linestrings [(x, y), ...] in tile pixels.

    thr        mask threshold (with thr_hi: the low hysteresis threshold)
    thr_hi     hysteresis: keep components of prob > thr only if they contain a pixel > thr_hi
    spur_px    prune terminal edges shorter than this (3 passes)
    bridge_px  dead-end gap bridging radius. bridge_p == 0: the original rule (link to the nearest node of another
               component). bridge_p > 0: probability-guided rule (_bridge_prob): link a dead end to any point of
               the graph ahead of it (within bridge_angle degrees) whose straight connection has mean road
               probability >= bridge_p, unless the two are already joined by a short path
    border_px  extend dead ends that point at the tile border and stop within border_px of it to the border
    end_prob   optional road-end probability map (jobs/train_road.py --kp 1). A dead end is "confirmed" if the map
               exceeds end_thr within end_r px of its tip. Confirmed ends are kept (and snapped to the map's peak);
               unconfirmed ones are treated as breaks: only they are bridged (bridge_px / bridge_p), and those
               that stay dead and are shorter than spur_unconf_px are pruned as spurious. Dead ends within
               12 px of the tile border are roads leaving the tile and are left alone.
    """
    if thr_hi is not None and thr_hi > thr:
        n0, lab0 = cv2.connectedComponents((prob > thr).astype(np.uint8), connectivity=8)
        strong = np.unique(lab0[prob > thr_hi])
        b = np.isin(lab0, strong[strong > 0]).astype(np.uint8)
    else:
        b = (prob > thr).astype(np.uint8)
    if close_px:
        b = cv2.morphologyEx(b, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    big = [k for k in range(1, n) if st[k, cv2.CC_STAT_AREA] >= 4 * min_len_px]
    b = np.isin(lab, big)
    node_xy, edges = skeleton_graph(_skeleton(b))
    if not edges:
        return []
    geo = lambda u, v, p: [node_xy[u]] + p + [node_xy[v]]
    L = lambda pts: float(np.hypot(*np.diff(np.asarray(pts), axis=0).T).sum()) if len(pts) > 1 else 0.0
    E = [(u, v, geo(u, v, p)) for u, v, p in edges]
    for _ in range(3):  # prune short terminal spurs
        deg = {}
        for u, v, _p in E:
            deg[u] = deg.get(u, 0) + 1
            deg[v] = deg.get(v, 0) + 1
        keep = [e for e in E if not ((deg[e[0]] == 1) ^ (deg[e[1]] == 1) and L(e[2]) < spur_px)]
        if len(keep) == len(E):
            break
        E = keep
    if end_prob is not None and E:
        E = _use_ends(E, node_xy, prob, end_prob, end_thr, end_r, spur_unconf_px, bridge_px, bridge_p, bridge_angle,
                      snap_ends)
    elif bridge_px and E:
        E = _bridge_prob(E, node_xy, prob, bridge_px, bridge_p, bridge_angle) if bridge_p > 0 else \
            _bridge(E, node_xy, bridge_px)
    if border_px and E:
        E = _extend_to_border(E, prob.shape, border_px)
    out = []
    for u, v, pts in E:
        if L(pts) < 1:
            continue
        ls = LineString(pts)
        if simplify_px:
            ls = ls.simplify(simplify_px, preserve_topology=False)
        out.append(list(ls.coords))
    # drop isolated short pieces
    return _drop_small(out, min_len_px)


def _bridge(E, node_xy, r):
    """Connect each dead end to the nearest node of a *different* connected component within r pixels,
    or to the nearest node of its own component if that closes a gap along the end's direction."""
    import networkx as nx

    g = nx.Graph()
    for u, v, _ in E:
        g.add_edge(u, v)
    comp = {n: k for k, c in enumerate(nx.connected_components(g)) for n in c}
    deg = dict(g.degree())
    nodes = np.array(list(g.nodes()))
    xy = np.array([node_xy[n] for n in nodes])
    new = []
    for u in [n for n in nodes if deg[n] == 1]:
        d = np.hypot(*(xy - node_xy[u]).T)
        cand = [(d[k], nodes[k]) for k in np.argsort(d)[1:6] if d[k] <= r and comp[nodes[k]] != comp[u]]
        if cand:
            v = cand[0][1]
            new.append((u, v, [node_xy[u], node_xy[v]]))
            comp_v = comp[v]
            for n, c in list(comp.items()):
                if c == comp_v:
                    comp[n] = comp[u]
    return E + new


def _end_direction(pts, back=10.0):
    """Unit vector pointing out of the polyline's last point, measured over the last `back` pixels."""
    P = np.asarray(pts, np.float64)
    end = P[-1]
    d = np.hypot(*(P - end).T)
    k = np.flatnonzero(d >= back)
    ref = P[k[-1]] if len(k) else P[0]
    v = end - ref
    n = np.hypot(*v)
    return v / n if n > 0 else None


def _dead_ends(E):
    deg = {}
    for u, v, _ in E:
        deg[u] = deg.get(u, 0) + 1
        deg[v] = deg.get(v, 0) + 1
    out = []
    for k, (u, v, pts) in enumerate(E):
        if u == v:
            continue
        if deg[v] == 1:
            out.append((v, k, pts))
        if deg[u] == 1:
            out.append((u, k, pts[::-1]))
    return out


def _use_ends(E, node_xy, prob, end_prob, end_thr, end_r, spur_unconf_px, bridge_px, bridge_p, bridge_angle, snap,
              border_tol=12):
    """Road-end-aware clean-up of dead ends; see mask_to_lines."""
    H, W = prob.shape
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * end_r + 1, 2 * end_r + 1))
    emax = cv2.dilate(end_prob, k)
    Lp = lambda pts: float(np.hypot(*np.diff(np.asarray(pts, np.float64), axis=0).T).sum()) if len(pts) > 1 else 0.0

    def status(xy):
        x, y = xy
        if min(x, y, W - 1 - x, H - 1 - y) < border_tol:
            return "border"
        return "end" if emax[int(round(y)), int(round(x))] >= end_thr else "open"

    unconf = {u for u, _, pts in _dead_ends(E) if status(pts[-1]) == "open"}
    if bridge_px and bridge_p > 0 and unconf:
        E = _bridge_prob(E, node_xy, prob, bridge_px, bridge_p, bridge_angle, only=unconf)
    for _ in range(2):  # prune unconfirmed dead ends that could not be bridged
        drop = {kk for u, kk, pts in _dead_ends(E) if u in unconf and Lp(pts) < spur_unconf_px}
        if not drop:
            break
        E = [e for kk, e in enumerate(E) if kk not in drop]
        unconf |= {u for u, _, pts in _dead_ends(E) if status(pts[-1]) == "open"}
    if snap:
        E = [list(e) for e in E]
        for u, kk, pts in _dead_ends([tuple(e) for e in E]):
            if status(pts[-1]) != "end":
                continue
            x, y = int(round(pts[-1][0])), int(round(pts[-1][1]))
            x0, y0 = max(x - end_r, 0), max(y - end_r, 0)
            win = end_prob[y0:y + end_r + 1, x0:x + end_r + 1]
            if win.size == 0 or win.max() < end_thr:
                continue
            ys, xs = np.nonzero(win >= 0.9 * win.max())
            q = (float(x0 + xs.mean()), float(y0 + ys.mean()))
            a, b, epts = E[kk]
            epts = list(epts)
            if b == u and tuple(epts[-1]) == tuple(pts[-1]):
                epts[-1] = q
            else:
                epts[0] = q
            E[kk] = [a, b, epts]
            node_xy[u] = q
        E = [tuple(e) for e in E]
    return E


def _bridge_prob(E, node_xy, prob, r, min_p, max_angle, only=None):
    """Probability-guided gap bridging. For each dead end, candidate targets are points sampled every 3 px along
    every other edge (and nodes) within r px, inside a cone of +-max_angle around the end's direction. A candidate
    is accepted if the mean road probability along the straight link (ignoring 8 px at each end, which lie on road)
    is >= min_p and the graph does not already
    join the two points with a path shorter than 3x the link + 15 px. The closest accepted target wins; a target
    in the middle of an edge splits that edge into a new junction."""
    import networkx as nx

    E = [list(e) for e in E]
    H, W = prob.shape
    g = nx.Graph()
    for u, v, pts in E:
        L = float(np.hypot(*np.diff(np.asarray(pts), axis=0).T).sum())
        if not g.has_edge(u, v) or g[u][v]["w"] > L:
            g.add_edge(u, v, w=L)
    next_id = max(node_xy) + 1
    cos_max = np.cos(np.radians(max_angle))
    for u, k_end, pts in _dead_ends([tuple(e) for e in E]):
        if g.degree(u) != 1 or (only is not None and u not in only):  # bridged already / a confirmed end
            continue
        d = _end_direction(pts)
        if d is None:
            continue
        p0 = np.asarray(node_xy[u])
        best = None
        for k, (a, b, epts) in enumerate(E):
            P = np.asarray(epts, np.float64)
            seg = np.hypot(*np.diff(P, axis=0).T)
            cum = np.concatenate([[0], np.cumsum(seg)])
            if cum[-1] == 0:
                continue
            s = np.arange(0, cum[-1] + 1e-9, 3.0)
            Q = np.stack([np.interp(s, cum, P[:, 0]), np.interp(s, cum, P[:, 1])], 1)
            w = Q - p0
            dist = np.hypot(*w.T)
            ok = (dist > 2) & (dist <= r)
            if not ok.any():
                continue
            ok &= (w @ d) >= cos_max * np.maximum(dist, 1e-9)
            for j in np.flatnonzero(ok)[np.argsort(dist[ok])][:3]:
                if best is not None and dist[j] >= best[0]:
                    break
                n_s = max(int(dist[j]), 2)
                xs = np.clip(np.linspace(p0[0], Q[j, 0], n_s).round().astype(int), 0, W - 1)
                ys = np.clip(np.linspace(p0[1], Q[j, 1], n_s).round().astype(int), 0, H - 1)
                inner = prob[ys, xs][8:-8]  # the link's interior: its ends lie on road by construction
                if len(inner) < 2 or inner.mean() < min_p:
                    continue
                # already connected cheaply? (graph distance from u to the edge's nearer end)
                try:
                    gd = min(nx.shortest_path_length(g, u, a, weight="w") + s[j],
                             nx.shortest_path_length(g, u, b, weight="w") + cum[-1] - s[j])
                except nx.NetworkXNoPath:
                    gd = np.inf
                if gd < 3 * dist[j] + 15:
                    continue
                best = (dist[j], k, s[j], tuple(Q[j]))
                break
        if best is None:
            continue
        _, k, sj, q = best
        a, b, epts = E[k]
        P = np.asarray(epts, np.float64)
        cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(P, axis=0).T))])
        if sj <= 1.5:
            t = a
        elif sj >= cum[-1] - 1.5:
            t = b
        else:  # split edge k at q
            t, next_id = next_id, next_id + 1
            node_xy[t] = q
            i = int(np.searchsorted(cum, sj, side="right"))
            E[k] = [a, t, [tuple(x) for x in P[:i]] + [q]]
            E.append([t, b, [q] + [tuple(x) for x in P[i:]]])
            g.add_edge(a, t, w=sj)
            g.add_edge(t, b, w=cum[-1] - sj)
        E.append([u, t, [node_xy[u], node_xy[t]]])
        g.add_edge(u, t, w=float(np.hypot(*(np.asarray(node_xy[t]) - p0))))
    return [tuple(e) for e in E]


def _extend_to_border(E, shape, max_px):
    """Extend dead ends that point at the tile border, and stop within max_px of it, straight to the border."""
    H, W = shape
    E = [list(e) for e in E]
    for u, k, pts in _dead_ends([tuple(e) for e in E]):
        d = _end_direction(pts)
        if d is None:
            continue
        x, y = pts[-1]
        ts = []
        if d[0] > 0.3:
            ts.append((W - 1 - x) / d[0])
        if d[0] < -0.3:
            ts.append(-x / d[0])
        if d[1] > 0.3:
            ts.append((H - 1 - y) / d[1])
        if d[1] < -0.3:
            ts.append(-y / d[1])
        if not ts:
            continue
        t = min(ts)
        if 0 < t <= max_px:
            q = (float(np.clip(x + t * d[0], 0, W - 1)), float(np.clip(y + t * d[1], 0, H - 1)))
            a, b, epts = E[k]
            E[k] = [a, b, list(epts) + [q]] if epts[-1] == pts[-1] and b == u else [a, b, [q] + list(epts)]
    return [tuple(e) for e in E]


def _drop_small(lines, min_len):
    if not lines:
        return lines
    import networkx as nx

    key = lambda p: (round(p[0], 3), round(p[1], 3))
    g = nx.MultiGraph()
    for k, ln in enumerate(lines):
        g.add_edge(key(ln[0]), key(ln[-1]), k=k, length=LineString(ln).length)
    keep = set()
    for c in nx.connected_components(g):
        sub = g.subgraph(c)
        if sum(d["length"] for *_, d in sub.edges(data=True)) >= min_len:
            keep |= {d["k"] for *_, d in sub.edges(data=True)}
    return [ln for k, ln in enumerate(lines) if k in keep]
