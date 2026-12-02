"""Build (and optionally upload) the radar story Space: sar_story/index.html plus its streamed assets.

Imagery (WebP, lon/lat, transparent where there is no data), one set per layer, each with a 4 m overview, 1 m tiles
(1024 px) and 0.5 m insets at the story places:
  img/mean/      registered mean of the Umbra VV collects (jobs/sar_vegas_fuse.py: umbra_mean_vv.tif)
  img/single/    the registered Umbra pass the single-pass footprints come from (2025-10-24, east-looking, 38 deg)
  img/capella/   the Capella HH pass (2023-11-19)
  img/wv3/       the WorldView-3 strip tiles (from the main story's assets) that overlap the radar area
Vectors (binary chunks, the main story's format), all from ONE satellite pass each (jobs/sar_mv.py product):
  sp_umbra    single-pass model on the Umbra pass (attrs conf, height, area)
  sp_capella  single-pass model on the Capella pass (attrs conf, height, area)
  zeroshot    SpaceNet 6 radar model as is, on the same Umbra pass (attrs conf, area)
plus overture and optical (the WorldView-3 footprints).

  python scripts/build_sar_space.py --fused <fused_ft dir> --products <single_pass_products dir> \
      --single <registered tif> --overture data/overture/vegas_sar_area.parquet --optical <parquet> \
      --wv3 <main story assets> --out <dir> [--upload Rootkit29/spacenet-sar-speedrun] [--txt_chunks]

--txt_chunks writes the vector chunks as base64(gzip(binary)) .txt files, for hosts that serve only web types (the
claude.ai artifact copy); the page decodes either form.
"""
import base64
import gzip
import argparse
import json
import shutil
import sys
import urllib.request
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
import rasterio
from PIL import Image
from rasterio.warp import transform_bounds
from shapely import wkt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_sar_story_assets import rgba, save, to_ll, write_chunks  # noqa: E402

DECK = "https://unpkg.com/deck.gl@9.1.12/dist.min.js"
UMBRA = "umbra_2025-10-24-18-41-30_UMBRA-10"
CAPELLA = "capella_C09_SP_GEO_HH_20231119132416"
PLACES = {"west": (-115.1925, 36.1105, 15.9), "strip": (-115.1745, 36.1090, 15.6), "overlap": (-115.1720, 36.1270, 15.6)}
CARD = """---
title: SpaceNet SAR Speedrun
emoji: 📡
colorFrom: gray
colorTo: yellow
sdk: static
app_file: index.html
pinned: false
license: cc-by-sa-4.0
short_description: "Can one radar satellite pass map buildings? Las Vegas"
---

# Can one radar satellite pass map buildings?

A scroll-driven story, set on a WebGL map (deck.gl) of the Las Vegas Strip seen by radar satellites. It is the radar
companion to [SpaceNet 2 Speedrun](https://huggingface.co/spaces/Rootkit29/spacenet-speedrun).

* **Radar:** Umbra spotlight collects (VV, 2025) and one Capella collect (HH, 2023), all open data, registered
  onto one 0.5 m grid. The image layers are one Umbra pass, one Capella pass, and (for illustration only) the mean
  of 45 Umbra passes (`img/`).
* **Footprints, one satellite pass each:** a single-pass model (fine-tuned on Overture outlines, with the pass's
  incidence angle as input and a height head) run on the Umbra pass and on the Capella pass, with a height per
  footprint; and the SpaceNet 6 airborne-radar model as is on the same Umbra pass. They are shown with Overture Maps
  buildings and the WorldView-3 optical footprints (`vec/`). Each layer streams by viewport.
* **Data:** the radar footprints are config `sar` of
  [Rootkit29/vegas-wv3-building-footprints](https://huggingface.co/datasets/Rootkit29/vegas-wv3-building-footprints).
* **Code and full write-up** (sections 8c and 8d):
  [github.com/dlindenbaum/Spacenet-Speedrun](https://github.com/dlindenbaum/Spacenet-Speedrun)

Radar: Umbra Open Data and Capella Space Open Data (CC BY 4.0); SpaceNet 6 (Capella Space, CC BY-SA 4.0). Optical
imagery and labels: SpaceNet (Maxar, CosmiQ Works), CC BY-SA 4.0. Overture Maps buildings, release 2026-11-18.
Terrain: Copernicus GLO-30.
"""


def image_set(out, key, tif, bll, places):
    W_, S_, E_, N_ = bll
    dlat = 1 / 111320.0
    dlon = 1 / (111320.0 * np.cos(np.radians((S_ + N_) / 2)))
    w1, h1 = int(round((E_ - W_) / dlon)), int(round((N_ - S_) / dlat))
    img = to_ll(tif, bll, w1, h1)
    res = {"ov": [], "tiles": [], "full": {}}
    ov = np.asarray(Image.fromarray(img).resize((w1 // 4, h1 // 4), Image.BILINEAR))
    oh, ow = ov.shape
    for r in range(2):
        for c in range(2):
            ys, xs = slice(r * oh // 2, (r + 1) * oh // 2), slice(c * ow // 2, (c + 1) * ow // 2)
            if save(rgba(ov[ys, xs]), out / f"img/{key}/ov_{r}_{c}.webp", 72):
                res["ov"].append({"f": f"img/{key}/ov_{r}_{c}.webp",
                                  "b": [W_ + xs.start * 4 * dlon, N_ - ys.stop * 4 * dlat, W_ + xs.stop * 4 * dlon,
                                        N_ - ys.start * 4 * dlat]})
    T = 1024
    for r in range(0, h1, T):
        for c in range(0, w1, T):
            tile = img[r:r + T, c:c + T]
            if save(rgba(tile), out / f"img/{key}/t_{r // T}_{c // T}.webp", 70):
                res["tiles"].append({"f": f"img/{key}/t_{r // T}_{c // T}.webp",
                                     "b": [W_ + c * dlon, N_ - (r + tile.shape[0]) * dlat,
                                           W_ + (c + tile.shape[1]) * dlon, N_ - r * dlat]})
    for name, (lon, lat, _) in places.items():
        hb = [lon - 256 * dlon, lat - 256 * dlat, lon + 256 * dlon, lat + 256 * dlat]
        if save(rgba(to_ll(tif, hb, 1024, 1024)), out / f"img/{key}/full_{name}.webp", 80):
            res["full"][name] = {"f": f"img/{key}/full_{name}.webp", "b": hb}
    print(key, len(res["ov"]), "overview,", len(res["tiles"]), "tiles,", len(res["full"]), "insets", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    for k in ("fused", "products", "single", "overture", "optical", "wv3", "out"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--upload", default="")
    ap.add_argument("--txt_chunks", action="store_true")
    a = ap.parse_args()
    out = Path(a.out)
    shutil.rmtree(out, ignore_errors=True)
    (out / "vec").mkdir(parents=True)
    (out / "vendor").mkdir()
    fused = Path(a.fused)
    with rasterio.open(fused / "umbra_mean_vv.tif") as s:
        bll = list(transform_bounds(s.crs, "EPSG:4326", *s.bounds))
    man = {"unit_deg": 1e-6, "bounds": bll, "images": {}, "layers": {},
           "places": {k: {"center": [lon, lat], "zoom": z} for k, (lon, lat, z) in PLACES.items()}}
    man["images"]["mean"] = image_set(out, "mean", fused / "umbra_mean_vv.tif", bll, PLACES)
    man["images"]["single"] = image_set(out, "single", a.single, bll, PLACES)
    man["images"]["capella"] = image_set(out, "capella", fused / "capella_hh.tif", bll, PLACES)
    # WorldView-3: the main story's tiles that overlap the radar area
    wm = json.loads((Path(a.wv3) / "manifest.json").read_text())
    inter = lambda b: b[0] < bll[2] and b[2] > bll[0] and b[1] < bll[3] and b[3] > bll[1]
    wv = {"ov": [], "tiles": [], "full": {}}
    for kind, src in (("ov", wm["overview"]), ("tiles", wm["l4"])):
        for t in src:
            if inter(t["b"]):
                dst = out / "img/wv3" / Path(t["f"]).name.replace(".webp", f"_{kind}.webp")
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(Path(a.wv3) / t["f"], dst)
                wv[kind].append({"f": f"img/wv3/{dst.name}", "b": t["b"]})
    man["images"]["wv3"] = wv
    print("wv3", len(wv["ov"]), "overview,", len(wv["tiles"]), "tiles")

    def vec_layer(name, g, attrs):
        ch = write_chunks(out, name, g.geometry.values if hasattr(g, "geometry") else g, attrs, bll)
        man["layers"][name] = {"attrs": list(attrs), "chunks": ch, "n": int(sum(c["n"] for c in ch))}
        print(name, man["layers"][name]["n"], "features in", len(ch), "chunks")

    t = pq.read_table(a.overture, columns=["src", "wkt"]).to_pydict()
    vec_layer("overture", np.array([wkt.loads(w) for w in t["wkt"]], dtype=object),
              {"src": np.array([0 if s == "OpenStreetMap" else 1 for s in t["src"]], np.uint8)})
    prod = Path(a.products)
    for name, f in (("sp_umbra", f"{UMBRA}__sar_sp"), ("sp_capella", f"{CAPELLA}__sar_sp"), ("zeroshot", f"{UMBRA}__sn6_as_is")):
        g = gpd.read_parquet(prod / f"{f}.parquet")
        at = {"conf": np.clip(g.confidence.values * 255, 0, 255).astype(np.uint8)}
        if "height_m" in g:
            at["height"] = np.clip(np.round(g.height_m.values), 0, 255).astype(np.uint8)
        at["area"] = np.clip(np.round(g.area_m2.values / 10), 0, 255).astype(np.uint8)
        vec_layer(name, g, at)
    g = gpd.read_parquet(a.optical)
    vec_layer("optical", g, {"conf": np.clip(g.confidence.values * 255, 0, 255).astype(np.uint8),
                             "area": np.clip(np.round(g.area_m2.values / 10), 0, 255).astype(np.uint8)})
    if a.txt_chunks:
        for L in man["layers"].values():
            for ch in L["chunks"]:
                src = out / ch["f"]
                dst = src.with_suffix(".txt")
                dst.write_text(base64.b64encode(gzip.compress(src.read_bytes(), 9)).decode())
                src.unlink()
                ch["f"] = str(dst.relative_to(out))
    (out / "manifest.json").write_text(json.dumps(man))
    fig = Path("results/sar_vegas/houses_closeup.jpg")
    if fig.exists():
        (out / "img").mkdir(exist_ok=True)
        shutil.copy(fig, out / "img/houses_closeup.jpg")
    (out / "vendor/deck.gl-9.1.12.min.js").write_bytes(urllib.request.urlopen(DECK, timeout=120).read())
    body = Path("sar_story/index.html").read_text().replace(DECK, "vendor/deck.gl-9.1.12.min.js")
    (out / "index.html").write_text(body)
    (out / "README.md").write_text(CARD)
    n = sum(1 for f in out.rglob("*") if f.is_file())
    print("built", n, "files,", round(sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e6, 1), "MB")
    if a.upload:
        from huggingface_hub import HfApi
        api = HfApi()
        api.create_repo(a.upload, repo_type="space", space_sdk="static", private=False, exist_ok=True)
        print(api.upload_folder(repo_id=a.upload, repo_type="space", folder_path=str(out),
                                commit_message="Radar story: single-pass footprints with heights"))


if __name__ == "__main__":
    main()
