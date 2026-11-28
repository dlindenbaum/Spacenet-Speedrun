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


def mask_to_lines(prob, thr=0.5, spur_px=20, bridge_px=0, min_len_px=20, simplify_px=1.5, close_px=3):
    """Road probability (HxW float, tile pixels) -> list of linestrings [(x, y), ...] in tile pixels."""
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
    if bridge_px and E:
        E = _bridge(E, node_xy, bridge_px)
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
