"""SN3 road centre-lines with their road type, in tile pixels, for the two-output (main / minor road) experiment.

Reads each training tile's geojson_roads_speed file (road_type 1 motorway .. 5 residential, 6 unclassified,
7 cart track) and converts lon/lat to tile pixels with the tile's bounds (EPSG:4326, 2.7e-6 deg per pixel).
Output: {tile id: [[road_type, [[x, y], ...]], ...]}; tiles without a label file get [].

  python scripts/prepare_sn3_types.py --bounds bounds.json --out data/sn3/road_labels_typed.json
"""
import argparse
import json
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

B = "https://spacenet-dataset.s3.amazonaws.com/spacenet/SN3_roads/train"
RES = 2.7e-6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bounds", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    bounds = json.loads(Path(a.bounds).read_text())
    tiles = {}
    for aoi in ("AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai", "AOI_5_Khartoum"):
        for k, b, *_ in bounds[f"sn3/{aoi}"]:
            if b:
                tiles[f"{aoi}_{re.search(r'_(img\d+)\.tif', k).group(1)}"] = (aoi, b)

    def one(item):
        i, (aoi, b) = item
        n = i.split("_")[-1]
        try:
            g = json.loads(urllib.request.urlopen(
                f"{B}/{aoi}/geojson_roads_speed/SN3_roads_train_{aoi}_geojson_roads_speed_{n}.geojson", timeout=90).read())
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return i, []
            raise
        out = []
        for f in g["features"]:
            geom = f["geometry"]
            parts = geom["coordinates"] if geom["type"] == "MultiLineString" else [geom["coordinates"]]
            for p in parts:
                if len(p) > 1:
                    out.append([int(f["properties"].get("road_type") or 0),
                                [[round((x - b[0]) / RES, 2), round((b[3] - y) / RES, 2)] for x, y, *_ in p]])
        return i, out

    with ThreadPoolExecutor(48) as ex:
        res = dict(ex.map(one, tiles.items()))
    Path(a.out).write_text(json.dumps(res))
    print(len(res), "tiles,", sum(len(v) for v in res.values()), "lines")


if __name__ == "__main__":
    main()
