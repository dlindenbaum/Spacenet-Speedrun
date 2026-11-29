"""manifest.json for the cloud-native map: every file the page can read, with its size and extent, plus per-city
start views. The page reads this one small file first; everything else is fetched by range request on demand.

  python scripts/map/build_manifest.py <out_dir>
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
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
    test = tiles[tiles["split"] == "test"]
    cities = {}
    for city, (x0, y0, x1, y1) in stats["_city_bounds"].items():
        t = test[test["city"] == city]
        b = t.geometry.bounds
        cx, cy = ((b.minx + b.maxx) / 2).values, ((b.miny + b.maxy) / 2).values
        # the test tile closest to the median of all test tiles: model roads, labels and (SN2 cities) imagery there
        k = int(np.argmin((cx - np.median(cx)) ** 2 + (cy - np.median(cy)) ** 2))
        cities[city] = dict(bounds=[x0, y0, x1, y1], focus=[round(float(cx[k]), 5), round(float(cy[k]), 5)], zoom=15.5,
                            note=NOTES.get(city, ""))
    basemap = dict(path="basemap/basemap.pmtiles", size=(out / "basemap/basemap.pmtiles").stat().st_size)
    files = [out / i["path"] for i in imagery] + [out / v["path"] for v in vectors.values()]
    files += [p for p in (out / "basemap").rglob("*") if p.is_file()]
    totals = dict(bytes=sum(p.stat().st_size for p in files), files=len(files),
                  features=sum(v["rows"] for v in vectors.values()), gigapixels=round(gpx, 1))
    m = dict(title="SpaceNet Speedrun cloud-native map", cities=cities, imagery=imagery, vectors=vectors,
             basemap=basemap, totals=totals, attribution=ATTRIBUTION)
    (out / "manifest.json").write_text(json.dumps(m, indent=1))
    print(json.dumps(totals), len(imagery), "COGs")


if __name__ == "__main__":
    main()
