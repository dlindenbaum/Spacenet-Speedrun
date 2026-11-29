"""Vector layers for the cloud-native map (map/index.html), as GeoParquet 1.1 files a browser can stream by viewport.

Every file: EPSG:4326 WKB geometry, a `bbox` covering struct (xmin/ymin/xmax/ymax), rows sorted by city and then
along a Hilbert curve, small zstd row groups. The Parquet footer therefore holds a min/max bbox per row group, and a
client reads the footer once and then fetches only the row groups that intersect its view (HTTP range requests).

Layers (one file each, all cities in one file):
  spacenet_tiles       SN2 building chips and SN3/SN5 road tiles, with their split in this project
  buildings_spacenet   SN2 building labels (train set: our train / tune / val)
  buildings_model      model footprints: whole Vegas strip (157k), plus our val chips in Paris / Shanghai / Khartoum
  roads_spacenet       SN3 + SN5 road centre-line labels (road type, lanes, paved / speed)
  roads_model          the shared buildings+roads model's road graph on our SN3 / SN5 test tiles (per-tile APLS)
  overture_places      Overture Maps places (POIs) over each imagery strip
  overture_roads       Overture Maps transportation segments over each strip
  overture_buildings   Overture Maps buildings over each strip (height / floors where known, source dataset)

  python scripts/map/build_vectors.py <out_dir> --cache <cache_dir> --repo <checkout of the roads branch files>
"""
import argparse
import csv
import json
import re
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import rasterio
import shapely
from shapely import wkt

S3 = "https://spacenet-dataset.s3.amazonaws.com"
OVERTURE = "s3://overturemaps-us-west-2/release/2026-11-18.0"
SN2 = ["AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai", "AOI_5_Khartoum"]
SN5 = ["AOI_7_Moscow", "AOI_8_Mumbai"]
CITY = {a: a.split("_", 2)[2] for a in SN2 + SN5}
ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.TIF")
csv.field_size_limit(10 ** 9)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def list_keys(prefix):
    keys, token = [], None
    while True:
        u = f"{S3}/?list-type=2&prefix={prefix}" + (f"&continuation-token={urllib.parse.quote(token)}" if token else "")
        x = urllib.request.urlopen(u, timeout=120).read().decode()
        keys += re.findall(r"<Key>([^<]+)</Key>", x)
        m = re.search(r"<NextContinuationToken>([^<]+)</NextContinuationToken>", x)
        if not m:
            return keys
        token = m.group(1)


def get(url, tries=5):
    for t in range(tries):
        try:
            return urllib.request.urlopen(url, timeout=120).read()
        except Exception:
            if t == tries - 1:
                raise
            time.sleep(2 * (t + 1))


def header(key):
    for t in range(5):
        try:
            with rasterio.Env(**ENV), rasterio.open(f"/vsicurl/{S3}/{key}") as r:
                return tuple(r.transform)[:6], r.width, r.height
        except Exception:
            time.sleep(2 * (t + 1))
    return None


def tile_id(key):
    """.../SN3_roads_train_AOI_2_Vegas_PS-RGB_img12.tif -> AOI_2_Vegas_img12"""
    m = re.search(r"(AOI_\d+_[A-Za-z]+)_PS-RGB_((?:img|chip)\d+)\.tif$", key)
    return f"{m.group(1)}_{m.group(2)}"


def transforms(cache, ds, splits=("train", "test_public"), aois=SN2):
    """{tile id: (affine 6-tuple, w, h, published split)} for every PS-RGB tile of a SpaceNet dataset (cached)."""
    f = cache / f"transforms_{ds}.json"
    if f.exists():
        return json.loads(f.read_text())
    keys = []
    for s in splits:
        for a in aois:
            keys += [(k, s) for k in list_keys(f"spacenet/{ds}/{s}/{a}/PS-RGB/") if k.endswith(".tif")]
    log(ds, len(keys), "tile headers")
    with ThreadPoolExecutor(64) as ex:
        hs = list(ex.map(lambda ks: header(ks[0]), keys))
    out = {tile_id(k) + ("" if s == "train" else "@test_public"): (*h, s) for (k, s), h in zip(keys, hs) if h}
    f.write_text(json.dumps(out))
    return out


def pix_to_geo(geom, t):
    a, b, c, d, e, f = t
    return shapely.transform(geom, lambda xy: np.c_[c + a * xy[:, 0] + b * xy[:, 1], f + d * xy[:, 0] + e * xy[:, 1]])


def tile_poly(t, w, h):
    a, _, c, _, e, f = t
    return shapely.box(c, f + e * h, c + a * w, f)


# ---------------------------------------------------------------------------------------------------- writing
def write(gdf, path, rows):
    """Sort by city, then Hilbert order inside each city; GeoParquet 1.1 with bbox covering; small row groups.

    Row groups never straddle two cities (each city is written as its own run of row groups), and only the bbox
    columns carry min/max statistics, which keeps the footer small: a client reads it once and from then on fetches
    only the row groups whose bbox intersects its view."""
    from geopandas.io.arrow import _geopandas_to_arrow

    gdf = gdf[~gdf.geometry.is_empty & gdf.geometry.notna()].copy()
    gdf["geometry"] = shapely.force_2d(gdf.geometry.values)
    gdf = gdf.drop(columns=[c for c in ("bbox",) if c in gdf.columns])
    parts = []
    for city in sorted(gdf["city"].unique()):
        g = gdf[gdf["city"] == city]
        parts.append(g.iloc[np.argsort(g.geometry.hilbert_distance(level=16).values, kind="stable")])
    gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), geometry="geometry", crs="EPSG:4326")
    table = _geopandas_to_arrow(gdf, index=False, schema_version="1.1.0", write_covering_bbox=True)
    stats_cols = ["bbox.xmin", "bbox.ymin", "bbox.xmax", "bbox.ymax"]
    cities = gdf["city"].values
    with pq.ParquetWriter(path, table.schema, compression="zstd", write_statistics=stats_cols) as w:
        start = 0
        for city in sorted(set(cities)):
            n = int((cities == city).sum())
            w.write_table(table.slice(start, n), row_group_size=rows)
            start += n
    md = pq.ParquetFile(path).metadata
    log(f"{path.name}: {len(gdf):,} rows, {md.num_row_groups} row groups, {path.stat().st_size / 1e6:.1f} MB")
    return {"rows": len(gdf), "row_groups": md.num_row_groups, "bytes": path.stat().st_size}


# ---------------------------------------------------------------------------------------------------- layers
def layer_tiles(cache, repo):
    sp = json.loads((cache / "splits.json").read_text())
    js = json.loads((repo / "results/roads/joint_split.json").read_text())
    s2 = {i: "val" for i in sp["val"]}
    s2.update({i: "tune" for i in js["building_tune"]})
    s3 = {i: "test" for i in js["road_test"]}
    s3.update({i: "tune" for i in js["road_tune"]})
    s3.update({i: "train" for i in js["road_train"]})
    rows = []
    for ds, split_of in (("SN2_buildings", lambda i: s2.get(i, "train")), ("SN3_roads", lambda i: s3.get(i, "train"))):
        for k, (t, w, h, pub) in transforms(cache, ds).items():
            i = k.split("@")[0]
            rows.append(dict(dataset=ds.split("_")[0], tile=i, city=CITY[re.match(r"AOI_\d+_[A-Za-z]+", i).group(0)],
                             split="official test (unlabelled)" if pub == "test_public" else split_of(i),
                             geometry=tile_poly(t, w, h)))
    t5 = transforms(cache, "SN5_roads", splits=("train",), aois=SN5)
    test5 = set(pd.read_csv(cache / "mt_all_40k/road_test_predictions_sn5.csv")["ImageId"])
    for i, (t, w, h, _) in t5.items():
        rows.append(dict(dataset="SN5", tile=i, city=CITY[re.match(r"AOI_\d+_[A-Za-z]+", i).group(0)],
                         split="test" if i in test5 else "train / tune", geometry=tile_poly(t, w, h)))
    return gpd.GeoDataFrame(rows, crs="EPSG:4326"), 2048


def layer_buildings_spacenet(cache, repo):
    sp = json.loads((cache / "splits.json").read_text())
    js = json.loads((repo / "results/roads/joint_split.json").read_text())
    split = {i: "val" for i in sp["val"]}
    split.update({i: "tune" for i in js["building_tune"]})
    rows = []
    for a in SN2:
        raw = get(f"{S3}/spacenet/SN2_buildings/train/{a}/SN2_buildings_train_{a}_solutions.csv").decode()
        for r in csv.DictReader(raw.splitlines()):
            if r["PolygonWKT_Geo"].startswith("POLYGON EMPTY"):
                continue
            rows.append((r["ImageId"], CITY[a], split.get(r["ImageId"], "train"), r["PolygonWKT_Geo"]))
        log(a, len(rows), "SN2 labels so far")
    df = pd.DataFrame(rows, columns=["chip", "city", "split", "wkt"])
    g = gpd.GeoDataFrame(df.drop(columns="wkt"), geometry=shapely.from_wkt(df["wkt"].values), crs="EPSG:4326")
    g["area_m2"] = np.nan
    for c in g["city"].unique():
        m = g["city"] == c
        g.loc[m, "area_m2"] = g[m].to_crs(g[m].estimate_utm_crs()).area.round(1).values
    return g, 4096


def layer_buildings_model(cache, repo):
    strip = gpd.read_parquet(cache / "strip_footprints/aoi_2_vegas_buildings.parquet")
    strip = strip.drop(columns=[c for c in ("bbox",) if c in strip.columns])
    g1 = gpd.GeoDataFrame(dict(city="Vegas", product="whole-strip run", confidence=strip["confidence"].round(3),
                               area_m2=strip["area_m2"].round(1), spacenet_split=strip["spacenet_split"]),
                          geometry=strip.geometry.values, crs="EPSG:4326")
    tf = transforms(cache, "SN2_buildings")
    df = pd.read_csv(cache / "convnextb_unet_20k/val_predictions.csv")
    df = df[~df["ImageId"].str.startswith("AOI_2_Vegas") & ~df["PolygonWKT_Pix"].str.contains("EMPTY")]
    geoms = [pix_to_geo(wkt.loads(w), tf[i][0]) for i, w in zip(df["ImageId"], df["PolygonWKT_Pix"])]
    g2 = gpd.GeoDataFrame(dict(city=[CITY[re.match(r"AOI_\d+_[A-Za-z]+", i).group(0)] for i in df["ImageId"]],
                               product="held-out val chips", confidence=df["Confidence"].round(3).values,
                               spacenet_split="val"), geometry=geoms, crs="EPSG:4326")
    for c in g2["city"].unique():
        m = g2["city"] == c
        g2.loc[m, "area_m2"] = g2[m].to_crs(g2[m].estimate_utm_crs()).area.round(1).values
    g = pd.concat([g1, g2], ignore_index=True)
    g["model"] = "ConvNeXt-B U-Net (SN2, F1 0.755)"
    return gpd.GeoDataFrame(g, geometry="geometry", crs="EPSG:4326"), 4096


def _geojson_roads(key):
    d = json.loads(get(f"{S3}/{key}"))
    return [(f["properties"], f["geometry"]) for f in d.get("features", []) if f.get("geometry")]


def layer_roads_spacenet(cache, repo):
    js = json.loads((repo / "results/roads/joint_split.json").read_text())
    s3 = {i: "test" for i in js["road_test"]}
    s3.update({i: "tune" for i in js["road_tune"]})
    jobs = []
    for a in SN2:
        jobs += [(a, k, "SN3") for k in list_keys(f"spacenet/SN3_roads/train/{a}/geojson_roads/") if k.endswith(".geojson")]
    for a in SN5:
        jobs += [(a, k, "SN5") for k in list_keys(f"spacenet/SN5_roads/train/{a}/geojson_roads_speed/")
                 if k.endswith(".geojson")]
    log(len(jobs), "road label files")
    with ThreadPoolExecutor(48) as ex:
        res = list(ex.map(lambda j: _geojson_roads(j[1]), jobs))
    RT = {"1": "motorway", "2": "primary", "3": "secondary", "4": "tertiary", "5": "residential", "6": "unclassified",
          "7": "cart track"}
    rows = []
    for (a, k, ds), feats in zip(jobs, res):
        n = re.search(r"_((?:img|chip)\d+)\.geojson$", k).group(1)
        i = f"{a}_{n}"
        for p, geom in feats:
            sp = p.get("inferred_speed_mph")
            rows.append(dict(dataset=ds, city=CITY[a], tile=i, split=s3.get(i, "train") if ds == "SN3" else "",
                             road_type=RT.get(str(p.get("road_type", "")), str(p.get("road_type", ""))),
                             lanes=pd.to_numeric(p.get("lane_number"), errors="coerce"),
                             paved={"1": "paved", "2": "unpaved"}.get(str(p.get("paved", "")), ""),
                             speed_mph=float(sp) if sp not in (None, "") else np.nan,
                             geometry=shapely.geometry.shape(geom)))
    g = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    g = g[g.geom_type.isin(["LineString", "MultiLineString"])]
    return g, 4096


def _strip_roads(path, city):
    g = gpd.read_parquet(path)
    return gpd.GeoDataFrame(dict(dataset="whole strip", city=city, product="whole-strip run", tile="", tile_apls=np.nan,
                                 length_m=g["length_m"].round(1), model=g["model"]), geometry=g.geometry.values,
                            crs="EPSG:4326")


def layer_roads_model(cache, repo):
    """Vegas: the whole-strip road network (5-model ensemble + road-end-aware extraction, jobs/strip_roads.py on the
    roads branch, APLS 0.828 on the Vegas test tiles). Other cities: the shared buildings+roads model on our test tiles."""
    tf = transforms(cache, "SN3_roads")
    tf.update(transforms(cache, "SN5_roads", splits=("train",), aois=SN5))
    run = json.loads((repo / "results/roads/runs/mt_all_40k.json").read_text())["roads"]
    strip = cache / "strip_roads/aoi_2_vegas_roads.parquet"
    rows = []
    for ds in ("sn3", "sn5"):
        apls = run[ds].get("per_tile", {})
        df = pd.read_csv(cache / f"mt_all_40k/road_test_predictions_{ds}.csv")
        df = df[~df["WKT_Pix"].str.contains("EMPTY")]
        if strip.exists():
            df = df[~df["ImageId"].str.startswith("AOI_2_Vegas")]
        for i, w in zip(df["ImageId"], df["WKT_Pix"]):
            a = re.match(r"AOI_\d+_[A-Za-z]+", i).group(0)
            v = apls.get(i)
            geom = pix_to_geo(wkt.loads(w), tf[i][0])
            rows.append(dict(dataset=ds.upper(), city=CITY[a], product="test tiles", tile=i,
                             tile_apls=round(v, 3) if v is not None else np.nan, geometry=geom))
    g = gpd.GeoDataFrame(rows, crs="EPSG:4326")
    g["model"] = "shared ConvNeXt-B: SN2/4/6/8 buildings + SN3/5 roads"
    g["length_m"] = g.to_crs(g.estimate_utm_crs()).length.round(1)  # approximate outside the UTM zone; display only
    if strip.exists():
        g = pd.concat([_strip_roads(strip, "Vegas"), g], ignore_index=True)
    return gpd.GeoDataFrame(g, geometry="geometry", crs="EPSG:4326"), 4096


def layer_roads_model_main(cache, repo):
    """Main roads only (road types 1-5, no parking aisles or driveways), when the strip job has produced them."""
    f = sorted((cache / "strip_roads").glob("aoi_2_vegas_main_roads*.parquet"))
    if not f:
        raise FileNotFoundError("no main-road strip output yet (strip_roads/aoi_2_vegas_main_roads*.parquet)")
    return _strip_roads(f[-1], "Vegas"), 4096


def city_bounds(cache):
    """Extent of each imagery strip (SN2 cities: union of strip-file headers) or road tile set (SN5)."""
    f = cache / "city_bounds.json"
    if f.exists():
        return json.loads(f.read_text())
    out = {}
    for a in SN2:
        keys = [k for k in list_keys(f"AOIs/{a}/PS-RGB/") if k.upper().endswith(".TIF") and "_COG" not in k]
        with ThreadPoolExecutor(32) as ex:
            hs = [h for h in ex.map(header, keys) if h]
        xs = [h[0][2] for h in hs] + [h[0][2] + h[0][0] * h[1] for h in hs]
        ys = [h[0][5] for h in hs] + [h[0][5] + h[0][4] * h[2] for h in hs]
        out[CITY[a]] = [min(xs), min(ys), max(xs), max(ys)]
    for a in SN5:
        t = [v for k, v in transforms(cache, "SN5_roads", splits=("train",), aois=SN5).items() if k.startswith(a)]
        polys = shapely.union_all([tile_poly(*v[:3]) for v in t])
        out[CITY[a]] = list(polys.bounds)
    f.write_text(json.dumps(out))
    return out


def overture(cache, theme, sql_cols, where=""):
    c = duckdb.connect()
    c.sql("LOAD spatial; LOAD httpfs;")
    c.sql("CREATE SECRET anon (TYPE s3, KEY_ID '', SECRET '', REGION 'us-west-2')")
    parts = []
    for city, (x0, y0, x1, y1) in city_bounds(cache).items():
        q = (f"SELECT '{city}' AS city, {sql_cols}, ST_AsWKB(geometry) AS wkb FROM read_parquet('{OVERTURE}/theme={theme}/*')"
             f" WHERE bbox.xmin <= {x1} AND bbox.xmax >= {x0} AND bbox.ymin <= {y1} AND bbox.ymax >= {y0} {where}")
        t0 = time.time()
        df = c.sql(q).df()
        log(theme, city, len(df), f"{time.time() - t0:.0f}s")
        parts.append(df)
    df = pd.concat(parts, ignore_index=True)
    geom = shapely.from_wkb(df.pop("wkb").map(bytes).values)
    return gpd.GeoDataFrame(df, geometry=geom, crs="EPSG:4326")


def layer_overture_places(cache, repo):
    g = overture(cache, "places/type=place",
                 "id, names.primary AS name, basic_category AS category, taxonomy.hierarchy[1] AS category_group, "
                 "round(confidence, 2) AS confidence, websites[1] AS website, sources[1].dataset AS source",
                 "AND confidence >= 0.5")
    return g, 8192


def layer_overture_roads(cache, repo):
    g = overture(cache, "transportation/type=segment",
                 "subtype, class, names.primary AS name, road_surface[1].value AS surface, sources[1].dataset AS source",
                 "AND subtype IN ('road', 'rail')")
    return g, 4096


def layer_overture_buildings(cache, repo):
    g = overture(cache, "buildings/type=building",
                 "names.primary AS name, class, round(height, 1) AS height, num_floors, sources[1].dataset AS source")
    return g, 8192


LAYERS = {
    "spacenet_tiles": layer_tiles,
    "buildings_spacenet": layer_buildings_spacenet,
    "buildings_model": layer_buildings_model,
    "roads_spacenet": layer_roads_spacenet,
    "roads_model": layer_roads_model,
    "roads_model_main": layer_roads_model_main,
    "overture_places": layer_overture_places,
    "overture_roads": layer_overture_roads,
    "overture_buildings": layer_overture_buildings,
}


ROWS = {"spacenet_tiles": 2048, "overture_places": 8192, "overture_buildings": 8192}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--cache", required=True)
    ap.add_argument("--repo", required=True, help="directory holding results/roads/{joint_split.json,runs/mt_all_40k.json}")
    ap.add_argument("--layers", default=",".join(LAYERS))
    ap.add_argument("--rewrite", action="store_true", help="re-layout existing output files")
    a = ap.parse_args()
    out, cache, repo = Path(a.out), Path(a.cache), Path(a.repo)
    (out / "vectors").mkdir(parents=True, exist_ok=True)
    stats_f = out / "vectors" / "stats.json"
    stats = json.loads(stats_f.read_text()) if stats_f.exists() else {}
    for name in a.layers.split(","):
        if a.rewrite:  # re-layout an existing file without rebuilding it
            g, rows = gpd.read_parquet(out / "vectors" / f"{name}.parquet"), ROWS.get(name, 4096)
            if name in ("overture_buildings", "overture_roads"):
                g = g.drop(columns=[c for c in ("id",) if c in g.columns])
        else:
            g, rows = LAYERS[name](cache, repo)
        stats[name] = write(g, out / "vectors" / f"{name}.parquet", rows)
        stats_f.write_text(json.dumps(stats, indent=1))
    stats["_city_bounds"] = city_bounds(cache)
    stats_f.write_text(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
