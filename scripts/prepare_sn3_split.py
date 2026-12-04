"""Joint SpaceNet 2 (buildings) + SpaceNet 3 (roads) split with no shared ground between train and test.

SN3 road tiles (1300 px) and SN2 building chips (650 px) are cut from the same WorldView-3 strips on the same
0.3 m pixel grid: every SN3 tile is exactly a 2 x 2 block of SN2 chips, bit-identical in pixel values. About 63 %
of our SN2 `val` chips sit inside SN3 *training* tiles, so training roads on SN3 as-is would put SN2 validation
pixels into training.

The unit of the split is therefore the 400 m block (one cell of the 1300 px SN3 lattice, which is the same for
every tile of a city):
  * a block containing any SN2 `val` chip is TEST for both tasks: its SN3 tile (if labelled) is a road test tile,
    and the SN2 *train* chips inside it are dropped from all training (they share ground with the road test);
  * of the remaining labelled SN3 tiles, ~6 % (hash) are road TUNE (post-processing thresholds); SN2 train chips
    inside them are dropped from building training too;
  * SN2 `val` and the building `tune` split are exactly those of the earlier experiments, so building scores stay
    comparable with the 0.755 model; tune chips are masked out of road training as well.

SN3 `test_public` has no labels; it only matters because its tiles also contain SN2 chips (kept, buildings only).

Usage: python scripts/prepare_sn3_split.py --splits data/sn2/splits.json --out data/sn3/joint_split.json
       [--bounds cache.json]   (tile bounds are read from the public S3 headers if not cached)
"""
import argparse
import hashlib
import json
import re
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BUCKET = "https://spacenet-dataset.s3.amazonaws.com"
AOIS = ["AOI_2_Vegas", "AOI_3_Paris", "AOI_4_Shanghai", "AOI_5_Khartoum"]
PRE = {"sn2": "spacenet/SN2_buildings/train/{a}/PS-RGB/", "sn3": "spacenet/SN3_roads/train/{a}/PS-RGB/",
       "sn3test": "spacenet/SN3_roads/test_public/{a}/PS-RGB/"}
RES = 2.7e-6  # degrees per pixel, both datasets


def list_keys(prefix):
    out, tok = [], None
    while True:
        u = f"{BUCKET}/?list-type=2&prefix={prefix}" + ("&continuation-token=" + urllib.parse.quote(tok) if tok else "")
        t = urllib.request.urlopen(u, timeout=60).read().decode()
        out += re.findall(r"<Key>(.*?)</Key>", t)
        m = re.search(r"<NextContinuationToken>(.*?)</NextContinuationToken>", t)
        if not m:
            return [k for k in out if k.endswith(".tif")]
        tok = m.group(1)


def read_bounds():
    import rasterio

    def hdr(k):
        for _ in range(4):
            try:
                with rasterio.open(f"/vsicurl/{BUCKET}/{k}") as r:
                    return k, list(r.bounds)
            except Exception:
                pass
        return k, None

    res = {}
    for ds, pre in PRE.items():
        for a in AOIS:
            with ThreadPoolExecutor(64) as ex:
                res[f"{ds}/{a}"] = [list(x) for x in ex.map(hdr, list_keys(pre.format(a=a)))]
    return res


def image_id(key):
    m = re.search(r"(AOI_\d_\w+?)_PS-RGB_(img\d+)\.tif", key)
    return f"{m.group(1)}_{m.group(2)}"


def h(s, salt):
    return int(hashlib.md5((s + salt).encode()).hexdigest(), 16) % 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True, help="SN2 splits.json (train/val) from prepare_dataset.py")
    ap.add_argument("--out", required=True)
    ap.add_argument("--bounds", default="", help="optional cache of tile bounds (read from S3 and saved if missing)")
    ap.add_argument("--road_tune_pct", type=int, default=6)
    args = ap.parse_args()

    if args.bounds and Path(args.bounds).exists():
        B = json.loads(Path(args.bounds).read_text())
    else:
        B = read_bounds()
        if args.bounds:
            Path(args.bounds).write_text(json.dumps(B))
    sn2 = json.loads(Path(args.splits).read_text())
    sn2_split = {i: "val" for i in sn2["val"]}
    sn2_split.update({i: "train" for i in sn2["train"]})
    btune = {i for i in sn2["train"] if h(i, "tune") < 5}  # identical to train_seg.py

    q = lambda v: round(v / RES)
    out = {"road_train": [], "road_tune": [], "road_test": [], "quads": {}, "origin": {},
           "building_train": [], "building_tune": sorted(btune), "building_val": sorted(sn2["val"]),
           "dropped_building_train": [], "stats": {}}
    for a in AOIS:
        sn3 = [(image_id(k), q(b[0]), q(b[3])) for k, b in B[f"sn3/{a}"] if b]
        sn3t = [(image_id(k), q(b[0]), q(b[3])) for k, b in B[f"sn3test/{a}"] if b]
        chips = [(image_id(k), q(b[0]), q(b[3])) for k, b in B[f"sn2/{a}"] if b]
        # top-left corners in grid units; rows grow southward (y decreases), so index blocks from a northern ref
        X0 = sn3[0][1] % 1300
        Y0 = max(y for _, _, y in sn3 + sn3t + chips) // 1300 * 1300 + 1300 + sn3[0][2] % 1300
        assert all((x - X0) % 1300 == 0 and (Y0 - y) % 1300 == 0 for _, x, y in sn3 + sn3t), a
        assert all((x - X0) % 650 == 0 and (Y0 - y) % 650 == 0 for _, x, y in chips), a
        block_of = lambda x, y: ((x - X0) // 1300, (Y0 - y) // 1300)
        block_chips = defaultdict(dict)  # block -> {(row, col): chip id}
        for i, x, y in chips:
            block_chips[block_of(x, y)][(((Y0 - y) % 1300) // 650, ((x - X0) % 1300) // 650)] = i
        test_blocks = {b for b, d in block_chips.items() if any(sn2_split.get(i) == "val" for i in d.values())}
        tile_block = {i: block_of(x, y) for i, x, y in sn3 + sn3t}
        drop = set()
        for i, x, y in sn3:
            b = tile_block[i]
            d = block_chips.get(b, {})
            out["quads"][i] = [[d.get((r, c)) for c in (0, 1)] for r in (0, 1)]
            out["origin"][i] = [x, y]
            if b in test_blocks:
                out["road_test"].append(i)
                drop |= {c for c in d.values() if sn2_split.get(c) == "train"}
            elif h(i, "rtune") < args.road_tune_pct:
                out["road_tune"].append(i)
                drop |= {c for c in d.values() if sn2_split.get(c) == "train"}
            else:
                out["road_train"].append(i)
        for b, d in block_chips.items():  # chips in test blocks not covered by a labelled SN3 tile
            if b in test_blocks:
                drop |= {c for c in d.values() if sn2_split.get(c) == "train"}
        # sanity: every SN2 val chip is in a test block; quadrant bookkeeping matches tile bounds
        assert all(any(c in d.values() for b2, d in block_chips.items() if b2 in test_blocks)
                   for c in sn2["val"] if c.startswith(a)), a
        a_train = [c for c in sn2["train"] if c.startswith(a) and c not in btune]
        kept = [c for c in a_train if c not in drop]
        out["building_train"] += kept
        out["dropped_building_train"] += sorted(set(a_train) - set(kept))
        out["stats"][a] = dict(
            road_train=sum(i.startswith(a) for i in out["road_train"]),
            road_tune=sum(i.startswith(a) for i in out["road_tune"]),
            road_test=sum(i.startswith(a) for i in out["road_test"]),
            building_train=len(kept), building_train_dropped=len(a_train) - len(kept),
            building_val=sum(c.startswith(a) for c in sn2["val"]),
            road_train_quads_with_buildings=sum(1 for i in out["road_train"] if i.startswith(a)
                                                for row in out["quads"][i] for c in row
                                                if c and c in set(kept)))
    # verify quadrant geometry for every labelled tile against chip bounds
    chip_xy = {image_id(k): (q(b[0]), q(b[3])) for a in AOIS for k, b in B[f"sn2/{a}"] if b}
    for i, rows in out["quads"].items():
        x, y = out["origin"][i]
        for r in (0, 1):
            for c in (0, 1):
                if rows[r][c]:
                    assert chip_xy[rows[r][c]] == (x + 650 * c, y - 650 * r), (i, r, c)
    for k in ("road_train", "road_tune", "road_test", "building_train", "dropped_building_train"):
        out[k] = sorted(out[k])
    out["stats"]["total"] = {k: sum(v[k] for v in out["stats"].values()) for k in next(iter(out["stats"].values()))}
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out))
    print(json.dumps(out["stats"], indent=1))


if __name__ == "__main__":
    main()
