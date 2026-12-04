"""Strip assets for the roads story: the whole Vegas strip with our road network and Overture's, plus full-resolution
windows from parts of the strip SpaceNet never labelled. Adds them to <out>/data.json from build_road_story.py.

  python scripts/build_road_strip_assets.py data/road_story --roads data/strip_roads/aoi_2_vegas_roads.parquet \
      --stats data/strip_roads/aoi_2_vegas_roads.stats.json --overture data/overture/AOI_2_Vegas_segments.parquet \
      --vrt /tmp/vegas.vrt --stretch stretch.json --cmp results/roads/strip_vs_overture.json
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import shapely

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import strip_roads_vs_overture as SV  # noqa: E402

OVF = 24  # overview downsampling
ACC, OVC = (63, 208, 173), (255, 122, 182)  # page tokens --accent and --ov


def stretch8(a, st):
    lo, hi = np.array([s[0] for s in st])[:, None, None], np.array([s[1] for s in st])[:, None, None]
    z = a.sum(0) == 0
    x = (np.clip((a.astype(np.float32) - lo) / (hi - lo), 0, 1) * 255).astype(np.uint8)
    x[:, z] = 0
    return x.transpose(1, 2, 0)


def draw(shape, geoms, x0, y0, res, f, color, width):
    img = np.zeros(shape + (4,), np.uint8)
    for g in geoms:
        for p in getattr(g, "geoms", [g]):
            xy = np.asarray(p.coords)[:, :2]
            px = np.c_[(xy[:, 0] - x0) / res / f, (y0 - xy[:, 1]) / res / f]
            cv2.polylines(img, [(px * 16).round().astype(np.int32)], False, (*color, 255), width, cv2.LINE_AA, shift=4)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--roads", required=True)
    ap.add_argument("--stats", required=True)
    ap.add_argument("--overture", required=True)
    ap.add_argument("--vrt", required=True)
    ap.add_argument("--stretch", required=True)
    ap.add_argument("--cmp", required=True)
    ap.add_argument("--roads_main", default="", help="main-roads network (jobs/strip_roads.py --cfg_main)")
    a = ap.parse_args()
    import geopandas as gpd
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.windows import Window

    out = Path(a.out)
    (out / "strip").mkdir(parents=True, exist_ok=True)
    st = json.loads(Path(a.stats).read_text())
    x0, res, y0, _ = st["transform"]
    W, H = st["mosaic_px"]
    stretch = json.loads(Path(a.stretch).read_text())["AOI_2_Vegas"]
    ours = gpd.read_parquet(a.roads).geometry.values
    ours_main = gpd.read_parquet(a.roads_main).geometry.values if a.roads_main else None
    ov = pd.read_parquet(a.overture)
    ov = ov[(ov.subtype == "road") & ~ov["class"].isin(SV.NOT_DRIVABLE)]
    ovg = shapely.from_wkb(ov.wkb.values)
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF,.vrt")

    # ---- whole strip, 1/24
    with rasterio.Env(**env), rasterio.open(a.vrt) as s:
        img = s.read(out_shape=(3, H // OVF, W // OVF), resampling=Resampling.average)
    rgb = stretch8(img, stretch)
    valid = rgb.sum(2) > 0
    cv2.imwrite(str(out / "strip/overview.jpg"), cv2.cvtColor((rgb * 0.62).astype(np.uint8), cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, 78])
    shape = rgb.shape[:2]
    layers = [("ours", ours, ACC), ("overture", ovg, OVC)] + ([("main", ours_main, (245, 247, 248))] if a.roads_main else [])
    for name, geoms, col in layers:
        lay = draw(shape, geoms, x0, y0, res, OVF, col, 1)
        lay[~valid] = 0  # Overture beyond the imagery is not comparable
        from PIL import Image
        Image.fromarray(lay).save(out / f"strip/{name}.webp", "WEBP", quality=82, method=6)
    D = json.loads((out / "data.json").read_text())
    cmp_ = json.loads(Path(a.cmp).read_text())
    U, C = cmp_["unseen_strip_windows"]["overture|ours"], cmp_["calibration_vegas_test_tiles"]
    D["tiles"]["strip_overview"] = dict(ds="strip", city="Vegas", roles=["strip:overview"], w=shape[1], h=shape[0],
                                        image="strip/overview.jpg", rasters={"ours_r": "strip/ours.webp",
                                                                             "overture_r": "strip/overture.webp",
                                                                             **({"main_r": "strip/main.webp"} if a.roads_main else {})},
                                        apls={}, lines={}, km=cmp_["totals"]["ours_km"])

    # ---- full-resolution windows from never-labelled ground
    per = {k: v["overture|ours"] for k, v in cmp_["per_window"]["strip"].items()
           if "overture|ours" in v and v["overture|ours"][0] is not None and v["overture|ours"][1]}
    keys = sorted(per, key=lambda k: per[k][0])
    rec = lambda k: per[k][1][2] / max(per[k][1][0], 1)
    prec = lambda k: per[k][1][3] / max(per[k][1][1], 1)
    dense = [k for k in keys if per[k][1][0] > 2500]
    picks = {"strip:median": dense[len(dense) // 2],
             "strip:ours_more": min((k for k in dense if k != dense[len(dense) // 2]), key=prec),
             "strip:osm_more": min((k for k in dense if k != dense[len(dense) // 2]), key=rec)}
    tree_o, tree_v = shapely.STRtree(ours), shapely.STRtree(ovg)
    tree_m = shapely.STRtree(ours_main) if a.roads_main else None
    for role, k in picks.items():
        r, c = (int(t[1:]) for t in k.split("_")[1:])
        left, top = x0 + c * res, y0 - r * res
        with rasterio.Env(**env), rasterio.open(a.vrt) as s:
            im = stretch8(s.read(window=Window(c, r, 1300, 1300), boundless=True, fill_value=0), stretch)
        cv2.imwrite(str(out / f"tiles/{k}.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        wbox = shapely.box(left, top - 1300 * res, left + 1300 * res, top)
        lo = SV.to_px([ours[i] for i in tree_o.query(wbox)], left, top)
        lv = SV.to_px([ovg[i] for i in tree_v.query(wbox)], left, top)
        r1 = lambda L: [[[round(x, 1), round(y, 1)] for x, y in l] for l in L]
        extra = {"ours_main": r1(SV.to_px([ours_main[i] for i in tree_m.query(wbox)], left, top))} if a.roads_main else {}
        D["tiles"][k] = dict(ds="strip", city="Vegas", roles=[role], size=1300, lines={"overture": r1(lv), "ours": r1(lo), **extra},
                             apls={"ours": round(per[k][0], 3)},
                             cover={"recall": round(rec(k), 3), "precision": round(prec(k), 3)})
        print(role, k, D["tiles"][k]["apls"], D["tiles"][k]["cover"])
    D["order"] = [o for o in D["order"] if not o.startswith("strip")] + ["strip_overview"] + list(picks.values())
    D["strip"] = dict(unseen=U, calibration={k: C[k] for k in ("spacenet|ours", "spacenet|overture", "overture|ours")},
                      totals=cmp_["totals"], n_windows=cmp_["n_strip_windows"])
    (out / "data.json").write_text(json.dumps(D, separators=(",", ":")))
    print("strip assets written", shape)


if __name__ == "__main__":
    main()
