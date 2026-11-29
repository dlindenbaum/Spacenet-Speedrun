"""The strip road network (jobs/strip_roads.py) against Overture / OpenStreetMap roads, calibrated on SpaceNet labels.

Three maps exist on the Vegas SN3 road-test tiles: SpaceNet's labels, Overture's road segments (97 % OpenStreetMap,
3 % TomTom in this area) and our strip product. There we measure each pair. Elsewhere only Overture and our product
exist, so on 1300 px windows of the strip that come no closer than 100 m to any SpaceNet chip (train, test or public
test), we measure ours against Overture and read the result against the calibration.

Measures, on 1300 px windows in metres (EPSG:4326 pixels scaled as in sn2/apls.py):
  APLS        with the first map as reference (sn2/apls.py)
  recall      share of the reference's length within 4 m of the other map
  precision   share of the other map's length within 4 m of the reference
Overture classes: "drivable" = road segments except footway / path / cycleway / steps / pedestrian / bridleway /
track; the calibration also reports drivable without service roads, to see which matches SpaceNet's labelling.

  python scripts/strip_roads_vs_overture.py --roads data/strip_roads/aoi_2_vegas_roads.parquet \
      --stats data/strip_roads/aoi_2_vegas_roads.stats.json --overture data/overture/AOI_2_Vegas_segments.parquet \
      --bounds /tmp/claude-0/sn3probe/bounds.json --out results/roads/strip_vs_overture.json
"""
import argparse
import json
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.geometry import LineString, MultiLineString, box
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sn2"))
import apls as A  # noqa: E402

RES = 2.7e-6
SC = A.pixel_scale("AOI_2_Vegas")
NOT_DRIVABLE = {"footway", "path", "cycleway", "steps", "pedestrian", "bridleway", "track"}
G = {}


def to_px(geoms, left, top, size=1300):
    """lon/lat lines -> list of pixel coordinate lists clipped to the window [left, top] + size px."""
    win = box(left, top - size * RES, left + size * RES, top)
    out = []
    for g in geoms:
        c = g.intersection(win)
        for p in getattr(c, "geoms", [c]):
            if p.geom_type == "LineString" and p.length > 0:
                xy = np.asarray(p.coords)
                out.append([((x - left) / RES, (top - y) / RES) for x, y in xy[:, :2]])
    return out


def coverage(ref, other, tol=4.0):
    m = lambda L: MultiLineString([LineString([(x * SC[0], y * SC[1]) for x, y in l]) for l in L if len(l) > 1])
    R_, O_ = m(ref), m(other)
    if R_.is_empty:
        return None
    rl, ol = R_.length, O_.length
    rec = R_.intersection(O_.buffer(tol)).length if not O_.is_empty else 0.0
    prec = O_.intersection(R_.buffer(tol)).length if not O_.is_empty else 0.0
    return rl, ol, rec, prec


def window(job):
    name, left, top, maps = job  # maps: {key: lon/lat geometries}
    px = {k: to_px(v, left, top) for k, v in maps.items()}
    res = {}
    for a, b in G["pairs"]:
        if a not in px or b not in px:
            continue
        r = A.apls(px[a], px[b], SC) if px[a] else None
        c = coverage(px[a], px[b])
        res[f"{a}|{b}"] = (None if r is None else r["apls"], c)
    return name, res


def summarise(rows):
    out = {}
    for key in sorted({k for r in rows for k in r}):
        ap = [r[key][0] for r in rows if key in r and r[key][0] is not None]
        cv = [r[key][1] for r in rows if key in r and r[key][1] is not None]
        rl, ol, rec, prec = (sum(x[i] for x in cv) for i in range(4)) if cv else (0, 0, 0, 0)
        out[key] = dict(apls=round(float(np.mean(ap)), 4) if ap else None, n=len(ap),
                        recall_4m=round(rec / rl, 4) if rl else None, precision_4m=round(prec / ol, 4) if ol else None,
                        ref_km=round(rl / 1000, 1), other_km=round(ol / 1000, 1))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roads", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--overture", required=True)
    ap.add_argument("--bounds", required=True, help="tile bounds cache (scripts/prepare_sn3_split.py --bounds)")
    ap.add_argument("--split", default=str(ROOT / "results/roads/joint_split.json"))
    ap.add_argument("--labels", default=str(ROOT / "data/sn3/road_labels.json"))
    ap.add_argument("--n_strip", type=int, default=400)
    ap.add_argument("--roads_main", default="", help="optional main-roads network (jobs/strip_roads.py --cfg_main)")
    ap.add_argument("--labels_main", default=str(ROOT / "data/sn3/road_labels_main.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    import geopandas as gpd

    ours = gpd.read_parquet(a.roads).geometry.values
    ov = pd.read_parquet(a.overture)
    ov["geom"] = shapely.from_wkb(ov.wkb)
    ov = ov[ov.subtype == "road"]
    drv = ov[~ov["class"].isin(NOT_DRIVABLE)]
    sets = {"ours": ours, "overture": drv.geom.values, "overture_noservice": drv[drv["class"] != "service"].geom.values,
            "osm": drv[drv.src == "OpenStreetMap"].geom.values}
    if a.roads_main:
        sets["ours_main"] = gpd.read_parquet(a.roads_main).geometry.values
    trees = {k: STRtree(v) for k, v in sets.items()}
    st = json.loads(Path(a.stats).read_text())
    B = json.loads(Path(a.bounds).read_text())
    split = json.loads(Path(a.split).read_text())
    gt = json.loads(Path(a.labels).read_text())
    gtm = json.loads(Path(a.labels_main).read_text()) if a.roads_main else {}
    test = set(split["road_test"])
    sn3 = {f"AOI_2_Vegas_img{k.split('_img')[1][:-4]}": b for k, b, *_ in B["sn3/AOI_2_Vegas"] if b}

    def maps_at(left, top):
        w = box(left, top - 1300 * RES, left + 1300 * RES, top)
        return {k: [sets[k][i] for i in trees[k].query(w)] for k in sets}

    # ---- calibration on Vegas SN3 road-test tiles: SpaceNet labels exist here
    cal_jobs = []
    for i in sorted(test & set(sn3)):
        if not gt.get(i):
            continue
        left, top = sn3[i][0], sn3[i][3]
        m = maps_at(left, top)
        m["spacenet"] = [LineString([(left + x * RES, top - y * RES) for x, y in l]) for l in gt[i] if len(l) > 1]
        if a.roads_main:
            m["spacenet_main"] = [LineString([(left + x * RES, top - y * RES) for x, y in l]) for l in gtm.get(i, [])
                                  if len(l) > 1]
        cal_jobs.append((i, left, top, m))
    G["pairs"] = [("spacenet", "ours"), ("spacenet", "overture"), ("spacenet", "overture_noservice"),
                  ("spacenet", "osm"), ("overture", "ours"), ("overture_noservice", "ours"),
                  ("spacenet_main", "ours_main"), ("spacenet_main", "overture_noservice"),
                  ("overture_noservice", "ours_main")]
    with ProcessPoolExecutor() as ex:
        cal = dict(ex.map(window, cal_jobs, chunksize=2))
    print("calibration tiles", len(cal), flush=True)

    # ---- unseen strip windows: 1300 px on the SN3 lattice, > 100 m from every SpaceNet chip
    x0, rx, y0, ry = st["transform"]
    W, H = st["mosaic_px"]
    chips = [box(*b) for key in B for k, b, *_ in B[key] if b and key.endswith("AOI_2_Vegas")]
    ctree = STRtree([c.buffer(100 * RES) for c in chips])
    lat0 = next(iter(sn3.values()))
    phase_x = round((lat0[0] - x0) / RES) % 1300
    phase_y = round((y0 - lat0[3]) / RES) % 1300
    cands = []
    for r in range(phase_y, H - 1300, 1300):
        for c in range(phase_x, W - 1300, 1300):
            left, top = x0 + c * RES, y0 - r * RES
            w = box(left, top - 1300 * RES, left + 1300 * RES, top)
            if len(ctree.query(w, predicate="intersects")):
                continue
            cands.append((f"strip_r{r}_c{c}", left, top))
    rng = np.random.default_rng(0)
    pick = [cands[i] for i in sorted(rng.choice(len(cands), min(a.n_strip, len(cands)), replace=False))]
    G["pairs"] = [("overture", "ours"), ("overture_noservice", "ours"), ("osm", "ours"), ("overture_noservice", "ours_main")]
    strip_jobs = [(n, l, t, maps_at(l, t)) for n, l, t in pick]
    strip_jobs = [j for j in strip_jobs if len(j[3]["overture"]) or len(j[3]["ours"])]
    with ProcessPoolExecutor() as ex:
        strip = dict(ex.map(window, strip_jobs, chunksize=2))
    print("strip windows", len(strip), "of", len(cands), "candidates", flush=True)

    # ---- totals
    utm = 32611
    gs = lambda g: gpd.GeoSeries(g, crs=4326).to_crs(utm)
    allbox = box(x0, y0 + H * ry, x0 + W * rx, y0)
    ours_km = float(gs(sets["ours"]).length.sum()) / 1000
    ours_main_km = float(gs(sets["ours_main"]).length.sum()) / 1000 if "ours_main" in sets else None
    ov_in = [g for g in sets["overture"] if g.intersects(allbox)]
    by_class = drv.assign(km=gs(drv.geom.values).length.values / 1000).groupby("class").km.sum().round(1).to_dict()
    out = dict(
        calibration_vegas_test_tiles=summarise(list(cal.values())),
        unseen_strip_windows=summarise(list(strip.values())),
        n_calibration_tiles=len(cal), n_strip_windows=len(strip), n_strip_candidates=len(cands),
        totals=dict(ours_km=round(ours_km, 1), ours_main_km=ours_main_km and round(ours_main_km, 1), overture_drivable_km_in_box=round(float(gs(ov_in).length.sum()) / 1000, 1),
                    overture_km_by_class=by_class,
                    overture_sources=ov.src.value_counts().to_dict()),
        per_window={"calibration": cal, "strip": strip})
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1, default=float))
    for part in ("calibration_vegas_test_tiles", "unseen_strip_windows"):
        print(part)
        for k, v in out[part].items():
            print(f"   {k:32s} APLS {v['apls']}  recall {v['recall_4m']}  precision {v['precision_4m']}  "
                  f"ref {v['ref_km']} km  other {v['other_km']} km  n {v['n']}")
    print(out["totals"])


if __name__ == "__main__":
    main()
