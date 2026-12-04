"""Lay out our SpaceNet 3 split in the directory structure albu's 2018 code expects (run inside the albu env).

  <root>/train/AOI_2_Vegas_Roads_Train/RGB-PanSharpen/RGB-PanSharpen_AOI_2_Vegas_img1.tif        (16-bit, as released)
  <root>/train/AOI_2_Vegas_Roads_Train/geojson/spacenetroads/spacenetroads_AOI_2_Vegas_img1.geojson
  <root>/test/AOI_2_Vegas_Roads_Test_Public/RGB-PanSharpen/...                                   (our test tiles)

train = every labelled tile outside our test blocks (road_train + road_tune, 2,181 tiles): his pipeline has no
tuning split, so he gets all non-test labels. test = our 599 road-test tiles. Files are today's SN3_roads/train
objects under their 2018 names. Tiles without roads (no label object in today's bucket, or no features) are staged
with a 0-byte label file, which his mask tool treats as "no roads" (os.stat(...).st_size == 0); his folds4.csv
lists all 2,780 tiles, so they were part of his training too.
"""
import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

B = "https://spacenet-dataset.s3.amazonaws.com/spacenet/SN3_roads/train"


def fetch(url):
    for k in range(6):
        try:
            return urllib.request.urlopen(url, timeout=180).read()
        except urllib.error.HTTPError as e:
            if e.code == 404 or k == 5:
                raise
            time.sleep(2 * (k + 1))
        except Exception:
            if k == 5:
                raise
            time.sleep(2 * (k + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="/sn2/sn3/joint_split.json")
    ap.add_argument("--root", default="/data")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: tiles per city and part")
    a = ap.parse_args()
    s = json.load(open(a.split))
    parts = {"train": sorted(s["road_train"] + s["road_tune"]), "test": sorted(s["road_test"])}
    jobs = []
    for part, ids in parts.items():
        seen = {}
        for i in ids:
            city, img = re.match(r"(AOI_\d_\w+?)_(img\d+)$", i).groups()
            seen[city] = seen.get(city, 0) + 1
            if a.limit and seen[city] > a.limit:
                continue
            d = f"{a.root}/{part}/{city}_Roads_{'Train' if part == 'train' else 'Test_Public'}"
            os.makedirs(f"{d}/RGB-PanSharpen", exist_ok=True)
            os.makedirs(f"{d}/geojson/spacenetroads", exist_ok=True)
            jobs.append((part, city, img, d))

    def one(j):
        part, city, img, d = j
        open(f"{d}/RGB-PanSharpen/RGB-PanSharpen_{city}_{img}.tif", "wb").write(
            fetch(f"{B}/{city}/PS-RGB/SN3_roads_train_{city}_PS-RGB_{img}.tif"))
        if part == "train":
            try:
                g = fetch(f"{B}/{city}/geojson_roads/SN3_roads_train_{city}_geojson_roads_{img}.geojson")
                if not json.loads(g).get("features"):
                    g = b""
            except urllib.error.HTTPError as e:  # the 231 tiles without roads have no label object today
                if e.code != 404:
                    raise
                g = b""
            open(f"{d}/geojson/spacenetroads/spacenetroads_{city}_{img}.geojson", "wb").write(g)

    with ThreadPoolExecutor(24) as ex:
        list(ex.map(one, jobs))
    print("staged", {p: sum(j[0] == p for j in jobs) for p in parts}, flush=True)


if __name__ == "__main__":
    main()
