"""APLS (Average Path Length Similarity), the SpaceNet 3 road-network metric.

A compact re-implementation of CosmiQ Works' reference code (github.com/CosmiQ/apls, `apls.py`), which pins a 2019
GDAL and cannot be installed alongside the rest of this project. It follows the reference step by step:

1. Ground truth (GT) and proposal linestrings -> graphs. Vertices shared by several linestrings become junctions;
   degree-2 chains are merged into single edges (osmnx `simplify_graph`); connected components whose longest
   shortest path is below a minimum length are dropped (5 m for GT, 3 m for proposals).
2. Control points: every node of a graph, plus midpoints injected every 50 m along each edge (edges shorter than
   37.5 m get none, 37.5-50 m get one) -> G_gt_cp, G_p_cp.
3. Each graph's control points are snapped onto the *other* graph (the original one, without midpoints): projected
   onto the nearest edge if it is within 4 m, splitting the edge there, or renaming the edge's end node if the
   projection lands on it (`allow_renaming=True`, the reference default).
4. For every pair of control points (a, b) with GT shortest path L >= 10 m:
   score 1 - min(1, |L - L'| / L), where L' is the path between the snapped points in the other graph;
   0 if there is no such path. A control point that could not be snapped scores 0 for every pair it starts.
   APLS_gt->prop and APLS_prop->gt are the means, and APLS is their harmonic mean (0 if either is 0).

Coordinates are metres. SpaceNet 3 tiles are in EPSG:4326 at 2.7e-6 degrees per pixel (SpaceNet 5: 3.11e-6 Moscow,
2.81e-6 Mumbai), so a pixel is `deg * 111320 * cos(lat)` m wide and `deg * 110574` m high (0.20 x 0.30 m in Paris,
0.29 x 0.30 m in Khartoum, 0.19 x 0.34 m in Moscow); `pixel_scale()` gives both. The reference converts to UTM and gets the same lengths.

Deviations from the reference, all minor:
* midpoints are injected on every edge (the reference's `is_curved_eps` switch has been set both ways across its
  versions; the SpaceNet papers describe 50 m spacing on all edges);
* graphs with > 500 GT nodes are scored exactly rather than on a 500-node sample (`make_graphs_yuge`);
* tiles with an empty GT graph are skipped (as in the reference); an empty proposal on a tile with roads scores 0.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString, Point

LINESTRING_DELTA = 50.0
MAX_SNAP = 4.0
MIN_PATH = 10.0
ENDPOINT_BUFF = 0.05
MAX_PROP_LINES = 4000
# city -> (latitude, degrees per pixel): SpaceNet 3 (2.7e-6) and SpaceNet 5 tiles
CITY = {"AOI_2_Vegas": (36.17, 2.7e-6), "AOI_3_Paris": (48.86, 2.7e-6), "AOI_4_Shanghai": (31.23, 2.7e-6),
        "AOI_5_Khartoum": (15.55, 2.7e-6), "AOI_7_Moscow": (55.72, 3.1115516441973963e-06),
        "AOI_8_Mumbai": (19.06, 2.810439729084619e-06)}


def pixel_scale(aoi):
    """(metres per pixel in x, in y) for a SpaceNet 3 / 5 tile (EPSG:4326, square pixels in degrees)."""
    lat, deg = CITY[aoi]
    return deg * 111320.0 * math.cos(math.radians(lat)), deg * 110574.0


class Graph:
    """Undirected multigraph: nodes {id: (x, y)}, edges {eid: (u, v, LineString from u to v)}."""

    def __init__(self):
        self.nodes, self.edges, self._eid = {}, {}, 0

    def copy(self):
        g = Graph()
        g.nodes, g.edges, g._eid = dict(self.nodes), dict(self.edges), self._eid
        return g

    def add_edge(self, u, v, line):
        self.edges[self._eid] = (u, v, line)
        self._eid += 1

    def length(self):
        return sum(e[2].length for e in self.edges.values())

    def all_pairs(self):
        """(node ids, matrix of shortest path lengths; inf where unreachable)."""
        ids = list(self.nodes)
        if not ids:
            return ids, np.zeros((0, 0))
        idx = {n: k for k, n in enumerate(ids)}
        w = {}
        for u, v, line in self.edges.values():
            if u == v:
                continue
            a, b = sorted((idx[u], idx[v]))
            w[(a, b)] = min(w.get((a, b), np.inf), max(line.length, 1e-9))
        if not w:
            D = np.full((len(ids), len(ids)), np.inf)
            np.fill_diagonal(D, 0)
            return ids, D
        r = np.array([k[0] for k in w] + [k[1] for k in w])
        c = np.array([k[1] for k in w] + [k[0] for k in w])
        d = np.array(list(w.values()) * 2)
        return ids, dijkstra(csr_matrix((d, (r, c)), shape=(len(ids), len(ids))), directed=False)


def graph_from_lines(lines, min_component=5.0, id_offset=0):
    """Linestrings (sequences of (x, y) in metres) -> simplified Graph with junctions at shared vertices."""
    key = lambda p: (round(p[0], 6), round(p[1], 6))
    vid, coords, segs = {}, [], []
    for ln in lines:
        pts = [key(p) for p in ln]
        pts = [p for k, p in enumerate(pts) if k == 0 or p != pts[k - 1]]
        for p in pts:
            if p not in vid:
                vid[p] = len(coords)
                coords.append(p)
        segs += [(vid[pts[k]], vid[pts[k + 1]]) for k in range(len(pts) - 1)]
    segs = list({tuple(sorted(s)) for s in segs if s[0] != s[1]})
    adj = [[] for _ in coords]
    for a, b in segs:
        adj[a].append(b)
        adj[b].append(a)
    deg = [len(x) for x in adj]
    is_node = [d != 2 for d in deg]
    used = set()
    chains = []
    for s in range(len(coords)):
        if not is_node[s] or deg[s] == 0:
            continue
        for nb in adj[s]:
            if (min(s, nb), max(s, nb)) in used:
                continue
            path, prev, cur = [s, nb], s, nb
            used.add((min(s, nb), max(s, nb)))
            while not is_node[cur]:
                nxt = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
                used.add((min(cur, nxt), max(cur, nxt)))
                path.append(nxt)
                prev, cur = cur, nxt
            chains.append(path)
    for a, b in segs:  # pure cycles of degree-2 vertices
        if (a, b) in used:
            continue
        is_node[a] = True
        path, prev, cur = [a, b], a, b
        used.add((a, b))
        while cur != a:
            nxt = adj[cur][0] if adj[cur][0] != prev else adj[cur][1]
            used.add((min(cur, nxt), max(cur, nxt)))
            path.append(nxt)
            prev, cur = cur, nxt
        chains.append(path)
    g = Graph()
    for path in chains:
        u, v = path[0] + id_offset, path[-1] + id_offset
        g.nodes[u], g.nodes[v] = coords[path[0]], coords[path[-1]]
        g.add_edge(u, v, LineString([coords[k] for k in path]))
    if min_component > 0 and g.nodes:
        ids, D = g.all_pairs()
        fin = np.isfinite(D)
        seen, drop = np.zeros(len(ids), bool), set()
        for k in range(len(ids)):
            if seen[k]:
                continue
            comp = np.flatnonzero(fin[k])
            seen[comp] = True
            if D[np.ix_(comp, comp)].max() < min_component:
                drop |= {ids[j] for j in comp}
        g.nodes = {n: p for n, p in g.nodes.items() if n not in drop}
        g.edges = {k: e for k, e in g.edges.items() if e[0] not in drop}
    return g


def insert_point(g, pid, pt, max_dist):
    """Snap point `pt` onto the nearest edge of g (in place) as node `pid`. Returns True if inserted."""
    if not g.edges or pid in g.nodes:
        return False
    eids = list(g.edges)
    lines = [g.edges[k][2] for k in eids]
    d = shapely.distance(np.array(lines, dtype=object), Point(pt))
    j = int(np.argmin(d))
    if d[j] > max_dist:
        return False
    u, v, line = g.edges[eids[j]]
    s = line.project(Point(pt))
    L = line.length
    if s <= ENDPOINT_BUFF or s >= L - ENDPOINT_BUFF:  # lands on an end node: rename it (allow_renaming)
        old = u if s <= ENDPOINT_BUFF else v
        g.nodes[pid] = g.nodes.pop(old)
        g.edges = {k: (pid if a == old else a, pid if b == old else b, ln) for k, (a, b, ln) in g.edges.items()}
        return True
    q = line.interpolate(s)
    g.nodes[pid] = (q.x, q.y)
    c = list(line.coords)
    cum = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.array(c), axis=0).T))])
    k = int(np.searchsorted(cum, s, side="right"))
    first = LineString(c[:k] + [(q.x, q.y)])
    second = LineString([(q.x, q.y)] + c[k:])
    del g.edges[eids[j]]
    g.add_edge(u, pid, first)
    g.add_edge(pid, v, second)
    return True


def with_midpoints(g, start_id, delta=LINESTRING_DELTA):
    out, nid = g.copy(), start_id
    for u, v, line in list(g.edges.values()):
        L = line.length
        if L < 0.75 * delta:
            continue
        ds = [0.5 * L] if L <= delta else np.linspace(0, L, len(np.arange(0, L, delta)) + 1)[1:-1]
        for d in ds:
            p = line.interpolate(d)
            insert_point(out, nid, (p.x, p.y), 5.0)
            nid += 1
    return out


def path_sim(native, prime):
    """One direction of APLS. native = all_pairs() of the graph whose nodes are the control points;
    prime = all_pairs() of the other graph with those control points snapped in (same node ids)."""
    ids, Dn = native
    pids, Dp = prime
    if not ids:
        return 0.0
    pidx = {n: k for k, n in enumerate(pids)}
    pi = np.array([pidx.get(n, -1) for n in ids])
    fin = np.isfinite(Dn)
    np.fill_diagonal(fin, False)
    missing = pi < 0
    n_missing = int(fin[missing].sum())  # unsnapped start: every reachable pair scores 0 (no length filter)
    ok = ~missing
    L = Dn[np.ix_(ok, np.ones(len(ids), bool))]
    use = fin[ok] & (L >= MIN_PATH)
    Lp = np.full(L.shape, np.inf)
    cols = pi >= 0
    if ok.any() and cols.any():
        Lp[:, cols] = Dp[np.ix_(pi[ok], pi[cols])]
    with np.errstate(invalid="ignore", divide="ignore"):
        d = np.where(np.isfinite(Lp), np.minimum(1.0, np.abs(L - Lp) / L), 1.0)
    n = n_missing + int(use.sum())
    return 0.0 if n == 0 else 1.0 - (n_missing + float(d[use].sum())) / n


def apls(gt_lines, prop_lines, scale=(1.0, 1.0)):
    """APLS for one tile. Lines are sequences of (x, y) pixel coordinates; `scale` = metres per pixel (x, y).
    Returns dict(apls, gt_onto_prop, prop_onto_gt) or None if the GT has no roads."""
    sx, sy = scale
    to_m = lambda lines: [[(x * sx, y * sy) for x, y in ln] for ln in lines]
    G = graph_from_lines(to_m(gt_lines), min_component=5.0)
    if not G.nodes:
        return None
    if len(prop_lines) > MAX_PROP_LINES:  # degenerate proposal (e.g. an untrained model): not worth scoring
        return dict(apls=0.0, gt_onto_prop=0.0, prop_onto_gt=0.0, too_large=True)
    P = graph_from_lines(to_m(prop_lines), min_component=3.0, id_offset=10 ** 7)
    if not P.nodes:
        return dict(apls=0.0, gt_onto_prop=0.0, prop_onto_gt=0.0)
    G_cp = with_midpoints(G, 5 * 10 ** 6)
    P_cp = with_midpoints(P, 2 * 10 ** 7)
    P_prime = P.copy()
    for n, p in G_cp.nodes.items():
        insert_point(P_prime, n, p, MAX_SNAP)
    G_prime = G.copy()
    for n, p in P_cp.nodes.items():
        insert_point(G_prime, n, p, MAX_SNAP)
    a = path_sim(G_cp.all_pairs(), P_prime.all_pairs())
    b = path_sim(P_cp.all_pairs(), G_prime.all_pairs())
    tot = 0.0 if a <= 0 or b <= 0 else 2 * a * b / (a + b)
    return dict(apls=tot, gt_onto_prop=a, prop_onto_gt=b)


def score_tiles(gt, pred, ids, aoi_of, workers=0):
    """gt/pred: {tile id: [linestring coords]}. Mean APLS per city over tiles with roads; overall = mean of cities
    (as on the SpaceNet 3 leaderboard)."""
    from collections import defaultdict

    def one(i):
        return i, apls(gt.get(i, []), pred.get(i, []), pixel_scale(aoi_of(i)))

    if workers:
        from concurrent.futures import ProcessPoolExecutor

        with ProcessPoolExecutor(workers) as ex:
            res = list(ex.map(_apls_star, [(gt.get(i, []), pred.get(i, []), pixel_scale(aoi_of(i))) for i in ids],
                              chunksize=4))
        res = list(zip(ids, res))
    else:
        res = [one(i) for i in ids]
    per = defaultdict(list)
    tiles = {}
    for i, r in res:
        if r is not None:
            per[aoi_of(i)].append(r["apls"])
            tiles[i] = r
    city = {a: float(np.mean(v)) for a, v in sorted(per.items())}
    return dict(overall_apls=float(np.mean(list(city.values()))) if city else 0.0, per_city=city,
                n_tiles={a: len(v) for a, v in per.items()}, per_tile=tiles)


def _apls_star(args):
    return apls(*args)


def path_sim_breakdown(native, prime):
    """path_sim, with the loss split by cause: 'unsnapped' (a control point of the pair has no edge of the other
    graph within 4 m), 'disconnected' (both snapped, no path) and 'length' (path exists, length differs).
    Returns (score, {cause: share of all pairs' loss}, n_pairs). Losses sum to 1 - score."""
    ids, Dn = native
    pids, Dp = prime
    if not ids:
        return 0.0, {}, 0
    pidx = {n: k for k, n in enumerate(pids)}
    pi = np.array([pidx.get(n, -1) for n in ids])
    fin = np.isfinite(Dn)
    np.fill_diagonal(fin, False)
    missing = pi < 0
    n_missing = int(fin[missing].sum())
    ok = ~missing
    L = Dn[ok]
    use = fin[ok] & (L >= MIN_PATH)
    Lp = np.full(L.shape, np.inf)
    cols = pi >= 0
    if ok.any() and cols.any():
        Lp[:, cols] = Dp[np.ix_(pi[ok], pi[cols])]
    end_unsnapped = np.broadcast_to(~cols, L.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        lenpen = np.minimum(1.0, np.abs(L - Lp) / L)
    n = n_missing + int(use.sum())
    if n == 0:
        return 0.0, {}, 0
    loss = dict(unsnapped=(n_missing + float((use & end_unsnapped).sum())) / n,
                disconnected=float((use & ~end_unsnapped & ~np.isfinite(Lp)).sum()) / n,
                length=float(lenpen[use & np.isfinite(Lp)].sum()) / n)
    return 1.0 - sum(loss.values()), loss, n


def apls_breakdown(gt_lines, prop_lines, scale=(1.0, 1.0)):
    """apls() plus the per-direction loss breakdown of path_sim_breakdown. None if the GT has no roads."""
    sx, sy = scale
    to_m = lambda lines: [[(x * sx, y * sy) for x, y in ln] for ln in lines]
    G = graph_from_lines(to_m(gt_lines), min_component=5.0)
    if not G.nodes:
        return None
    P = graph_from_lines(to_m(prop_lines), min_component=3.0, id_offset=10 ** 7)
    if not P.nodes or len(prop_lines) > MAX_PROP_LINES:
        return dict(apls=0.0, gt_onto_prop=0.0, prop_onto_gt=0.0, loss_gt={"empty": 1.0}, loss_prop={"empty": 1.0})
    G_cp, P_cp = with_midpoints(G, 5 * 10 ** 6), with_midpoints(P, 2 * 10 ** 7)
    P_prime, G_prime = P.copy(), G.copy()
    for n, p in G_cp.nodes.items():
        insert_point(P_prime, n, p, MAX_SNAP)
    for n, p in P_cp.nodes.items():
        insert_point(G_prime, n, p, MAX_SNAP)
    a, la, _ = path_sim_breakdown(G_cp.all_pairs(), P_prime.all_pairs())
    b, lb, _ = path_sim_breakdown(P_cp.all_pairs(), G_prime.all_pairs())
    tot = 0.0 if a <= 0 or b <= 0 else 2 * a * b / (a + b)
    return dict(apls=tot, gt_onto_prop=a, prop_onto_gt=b, loss_gt=la, loss_prop=lb,
                gt_len_m=G.length(), prop_len_m=P.length())
