"""Helpers for the radar story Space (scripts/build_sar_space.py): imagery pyramids and binary vector chunks.

Run on its own, it adds the spaceborne SAR layers (Las Vegas, jobs/sar_vegas_fuse.py) to an existing story-map asset
folder. The public story map no longer uses that; radar has its own Space.

Imagery (WebP, grayscale, transparent where there is no data), reprojected to lon/lat:
  img/sar/ov_{r}_{c}.webp    4 m overview of the whole SAR area
  img/sar/t_{r}_{c}.webp     1 m tiles (1024 px), loaded when zoomed in
  img/sar/full_{name}.webp   0.5 m insets at the story locations
  The picture is the registered mean of the Umbra VV collects (speckle averages out over ~45 looks); Capella HH fills
  the part of its footprint Umbra does not cover.
Vectors (same binary chunk format as scripts/build_story_assets.py):
  vec/sar_{i}_{j}.bin        fused SAR footprints, attrs conf, looks, area
  vec/ovsar_{i}_{j}.bin      Overture buildings in the SAR area outside the WorldView-3 strip, appended to the
                             existing "overture" layer (attrs src)

  python scripts/build_sar_story_assets.py <assets_dir> <fused_dir> <overture_parquet>
"""
import json
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pyarrow.parquet as pq
import rasterio
import shapely
from PIL import Image
from rasterio.transform import from_bounds
from rasterio.warp import Resampling, reproject, transform_bounds
from shapely import wkt

UNIT = 1e-6
GRID = 4
SIMPLIFY = 2e-6
INSETS = {"sar_strip_core": (-115.1745, 36.1090), "sar_overlap": (-115.1720, 36.1270),
          "sar_west": (-115.1925, 36.1105)}  # lon, lat centres: Strip resorts, WV3 overlap, warehouses west of I-15


def to_ll(src_path, bounds_ll, width, height, resampling=Resampling.average):
    dst = np.zeros((height, width), np.float32)
    with rasterio.open(src_path) as s:
        a = s.read(1).astype(np.float32)
        reproject(a, dst, src_transform=s.transform, src_crs=s.crs, src_nodata=0,
                  dst_transform=from_bounds(*bounds_ll, width, height), dst_crs="EPSG:4326", dst_nodata=0,
                  resampling=resampling, num_threads=4)
    return dst


def rgba(gray):
    g = np.clip((gray / 255.0) ** 0.8 * 255, 0, 255).astype(np.uint8)
    a = np.where(gray > 0, 255, 0).astype(np.uint8)
    return np.dstack([g, g, g, a])


def save(img, path, q=70):
    path.parent.mkdir(parents=True, exist_ok=True)
    if img[..., 3].max() == 0:
        return False
    Image.fromarray(img, "RGBA").save(path, "WEBP", quality=q, method=5)
    return True


def write_chunks(out, name, geoms, attrs, bounds, prefix=None):
    prefix = prefix or name
    xmin, ymin, xmax, ymax = bounds
    gx, gy = (xmax - xmin) / GRID, (ymax - ymin) / GRID
    geoms = shapely.simplify(np.asarray(geoms, dtype=object), SIMPLIFY, preserve_topology=True)
    cen = shapely.centroid(geoms)
    cx, cy = shapely.get_x(cen), shapely.get_y(cen)
    ok = (cx >= xmin) & (cx < xmax) & (cy >= ymin) & (cy < ymax)
    ci = np.clip(((cx - xmin) / gx).astype(int), 0, GRID - 1)
    cj = np.clip(((ymax - cy) / gy).astype(int), 0, GRID - 1)
    chunks = []
    for i in range(GRID):
        for j in range(GRID):
            sel = np.nonzero(ok & (ci == i) & (cj == j))[0]
            if not len(sel):
                continue
            ox, oy = xmin + i * gx - 0.01, ymax - (j + 1) * gy - 0.01
            starts, xy = [0], []
            for k in sel:
                p = geoms[k]
                if p.geom_type == "MultiPolygon":
                    p = max(p.geoms, key=lambda q: q.area)
                ring = np.asarray(p.exterior.coords)[:, :2]
                xy.append(np.clip(np.round((ring - [ox, oy]) / UNIT), 0, 65535).astype(np.uint16))
                starts.append(starts[-1] + len(ring))
            xy = np.concatenate(xy)
            f = out / "vec" / f"{prefix}_{i}_{j}.bin"
            with open(f, "wb") as fh:
                fh.write(np.array([len(sel), len(xy)], np.uint32).tobytes())
                fh.write(np.array(starts, np.uint32).tobytes())
                fh.write(xy.tobytes())
                for k in attrs:
                    fh.write(attrs[k][sel].tobytes())
            b = shapely.bounds(geoms[sel])
            chunks.append({"f": f"vec/{f.name}", "origin": [ox, oy], "n": int(len(sel)), "nv": int(len(xy)),
                           "b": [float(b[:, 0].min()), float(b[:, 1].min()), float(b[:, 2].max()), float(b[:, 3].max())],
                           "bytes": f.stat().st_size})
    return chunks


def main():
    out, fused, ov_path = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    man = json.loads((out / "manifest.json").read_text())
    with rasterio.open(fused / "umbra_mean_vv.tif") as s:
        bll = transform_bounds(s.crs, "EPSG:4326", *s.bounds)
    W_, S_, E_, N_ = bll
    # lon/lat pixel size ~ 1 m at this latitude
    dlat = 1 / 111320.0
    dlon = 1 / (111320.0 * np.cos(np.radians((S_ + N_) / 2)))
    w1, h1 = int(round((E_ - W_) / dlon)), int(round((N_ - S_) / dlat))
    umb = to_ll(fused / "umbra_mean_vv.tif", bll, w1, h1)
    cap = to_ll(fused / "capella_hh.tif", bll, w1, h1)
    img = np.where(umb > 0, umb, cap)
    sar = {"bounds": [W_, S_, E_, N_], "ov": [], "tiles": [], "full": {}}
    # overview at 4 m, 2x2
    ov = np.asarray(Image.fromarray(img).resize((w1 // 4, h1 // 4), Image.BILINEAR))
    oh, ow = ov.shape
    for r in range(2):
        for c in range(2):
            ys, xs = slice(r * oh // 2, (r + 1) * oh // 2), slice(c * ow // 2, (c + 1) * ow // 2)
            f = out / f"img/sar/ov_{r}_{c}.webp"
            if save(rgba(ov[ys, xs]), f, 72):
                sar["ov"].append({"f": f"img/sar/ov_{r}_{c}.webp",
                                  "b": [W_ + xs.start * 4 * dlon, N_ - ys.stop * 4 * dlat, W_ + xs.stop * 4 * dlon,
                                        N_ - ys.start * 4 * dlat]})
    # 1 m tiles
    T = 1024
    for r in range(0, h1, T):
        for c in range(0, w1, T):
            f = out / f"img/sar/t_{r // T}_{c // T}.webp"
            tile = img[r:r + T, c:c + T]
            if save(rgba(tile), f, 70):
                sar["tiles"].append({"f": f"img/sar/t_{r // T}_{c // T}.webp",
                                     "b": [W_ + c * dlon, N_ - (r + tile.shape[0]) * dlat, W_ + (c + tile.shape[1]) * dlon,
                                           N_ - r * dlat]})
    # 0.5 m insets (1024 px = 512 m)
    for name, (lon, lat) in INSETS.items():
        hb = [lon - 256 * dlon, lat - 256 * dlat, lon + 256 * dlon, lat + 256 * dlat]
        a = np.where(to_ll(fused / "umbra_mean_vv.tif", hb, 1024, 1024) > 0, to_ll(fused / "umbra_mean_vv.tif", hb, 1024, 1024),
                     to_ll(fused / "capella_hh.tif", hb, 1024, 1024))
        if save(rgba(a), out / f"img/sar/full_{name}.webp", 80):
            sar["full"][name] = {"f": f"img/sar/full_{name}.webp", "b": hb, "center": [lon, lat]}
    print("sar imagery", len(sar["ov"]), "overview,", len(sar["tiles"]), "tiles,", len(sar["full"]), "insets")

    g = gpd.read_parquet(fused / "vegas_sar_buildings.parquet")
    sar_chunks = write_chunks(out, "sar", g.geometry.values, {
        "conf": np.clip(g.confidence.values * 255, 0, 255).astype(np.uint8),
        "looks": np.clip(g.n_looks.values, 0, 255).astype(np.uint8),
        "area": np.clip(np.round(g.area_m2.values / 10), 0, 255).astype(np.uint8)}, sar["bounds"])
    man["layers"]["sar"] = {"attrs": ["conf", "looks", "area"], "chunks": sar_chunks, "n": int(len(g))}
    # Overture outside the WV3 strip (inside it the layer already exists)
    sw, ss, se, sn = man["bounds"]
    t = pq.read_table(ov_path, columns=["src", "wkt"]).to_pydict()
    geoms = np.array([wkt.loads(w) for w in t["wkt"]], dtype=object)
    cen = shapely.centroid(geoms)
    cx, cy = shapely.get_x(cen), shapely.get_y(cen)
    inside_strip = (cx >= sw) & (cx < se) & (cy >= ss) & (cy < sn)
    keep = ~inside_strip
    oc = write_chunks(out, "overture", geoms[keep],
                      {"src": np.array([0 if s == "OpenStreetMap" else 1 for s in np.array(t["src"])[keep]], np.uint8)},
                      sar["bounds"], prefix="ovsar")
    man["layers"]["overture"]["chunks"] = [c for c in man["layers"]["overture"]["chunks"]
                                           if not c["f"].startswith("vec/ovsar_")] + oc
    man["layers"]["overture"]["n"] = int(sum(c["n"] for c in man["layers"]["overture"]["chunks"]))
    res = json.loads((fused / "results.json").read_text())
    sar["product"] = res.get("product")
    man["sar"] = sar
    (out / "manifest.json").write_text(json.dumps(man))
    print("sar footprints", len(g), "in", len(sar_chunks), "chunks; overture +", int(keep.sum()), "outside the strip")


if __name__ == "__main__":
    main()
