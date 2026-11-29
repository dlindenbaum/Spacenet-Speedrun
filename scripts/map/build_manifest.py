"""manifest.json for the cloud-native map: every file the page can read, with its size and extent, plus per-city
start views. The page reads this one small file first; everything else is fetched by range request on demand.

  python scripts/map/build_manifest.py <out_dir>
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import transform_bounds

NOTES = {"Vegas": "SN2/SN3 · full strip", "Paris": "SN2/SN3", "Shanghai": "SN2/SN3", "Khartoum": "SN2/SN3",
         "Moscow": "SN5 roads", "Mumbai": "SN5 roads"}
ATTRIBUTION = ('Imagery and labels: <a href="https://spacenet.ai">SpaceNet</a> (Maxar, CC BY-SA 4.0) · '
               '<a href="https://overturemaps.org">Overture Maps</a> (ODbL / CDLA) · '
               'models: <a href="https://github.com/dlindenbaum/Spacenet-Speedrun">SpaceNet Speedrun</a>')


def main():
    out = Path(sys.argv[1])
    imagery = []
    gpx = 0.0
    for f in sorted((out / "imagery").rglob("*.tif")):
        if list(f.parent.glob(f.name + ".*tmp")):  # GDAL is still writing it
            continue
        with rasterio.open(f) as r:
            b = transform_bounds(r.crs, "EPSG:4326", *r.bounds)
            ovl = len(r.overviews(1))
            with rasterio.open(f, overview_level=ovl - 1) as o:
                valid = float((o.read(4) > 0).mean())
            gpx += r.width * r.height * valid / 1e9
        city = f.stem.split("_")[2]
        imagery.append(dict(city=city, path=str(f.relative_to(out)), size=f.stat().st_size,
                            bounds=[round(v, 7) for v in b]))
    # extra raster layers (model outputs), e.g. rasters/AOI_2_Vegas_road_prob.tif -> layer "road_prob"
    rasters = {}
    for f in sorted((out / "rasters").glob("*.tif")) if (out / "rasters").exists() else []:
        with rasterio.open(f) as r:
            b = transform_bounds(r.crs, "EPSG:4326", *r.bounds)
        lid = f.stem.split("_", 3)[3]
        rasters.setdefault(lid, []).append(dict(city=f.stem.split("_")[2], path=str(f.relative_to(out)),
                                                size=f.stat().st_size, bounds=[round(v, 7) for v in b]))
    stats = json.loads((out / "vectors/stats.json").read_text())
    vectors = {}
    for k, v in stats.items():
        if k.startswith("_"):
            continue
        f = out / f"vectors/{k}.parquet"
        with open(f, "rb") as fh:  # Parquet footer length: the 4 bytes before the trailing magic
            fh.seek(-8, 2)
            footer = int.from_bytes(fh.read(4), "little") + 8
        vectors[k] = dict(path=f"vectors/{k}.parquet", size=f.stat().st_size, footer=footer, rows=v["rows"],
                          row_groups=v["row_groups"])

    tiles = gpd.read_parquet(out / "vectors/spacenet_tiles.parquet")
    test = tiles[tiles["split"] == "test"].reset_index(drop=True)
    # start view per city: the test tile with the most labelled buildings (SN5 cities: road segments), so the first
    # screen shows imagery, labels, model buildings and model roads together
    feats = pd.concat([gpd.read_parquet(out / "vectors/buildings_spacenet.parquet", columns=["geometry"]),
                       gpd.read_parquet(out / "vectors/roads_spacenet.parquet", columns=["geometry"])])
    pts = gpd.GeoDataFrame(geometry=feats.geometry.representative_point().values, crs="EPSG:4326")
    counts = gpd.sjoin(pts, test[["geometry"]], predicate="within").groupby("index_right").size()
    test["n"] = counts.reindex(test.index).fillna(0).values
    cities = {}
    for city, (x0, y0, x1, y1) in stats["_city_bounds"].items():
        t = test[test["city"] == city]
        best = t.loc[t["n"].idxmax()].geometry.bounds
        focus = [round((best[0] + best[2]) / 2, 5), round((best[1] + best[3]) / 2, 5)]
        cities[city] = dict(bounds=[x0, y0, x1, y1], focus=focus, zoom=15.5, note=NOTES.get(city, ""))
    basemap = dict(path="basemap/basemap.pmtiles", size=(out / "basemap/basemap.pmtiles").stat().st_size)
    files = [out / i["path"] for i in imagery] + [out / v["path"] for v in vectors.values()]
    files += [out / i["path"] for v in rasters.values() for i in v]
    files += [p for p in (out / "basemap").rglob("*") if p.is_file()]
    totals = dict(bytes=sum(p.stat().st_size for p in files), files=len(files),
                  features=sum(v["rows"] for v in vectors.values()), gigapixels=round(gpx, 1))
    m = dict(title="SpaceNet Speedrun cloud-native map", cities=cities, imagery=imagery, rasters=rasters, vectors=vectors,
             basemap=basemap, totals=totals, attribution=ATTRIBUTION)
    (out / "manifest.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(totals), len(imagery), "COGs")


if __name__ == "__main__":
    main()
