"""Road-probability heatmap COG for the cloud-native map, from the whole-strip road job (jobs/strip_roads.py on the
roads branch). That job saves the 5-model ensemble's road probability for the whole strip as a 1/8-resolution PNG
(2.4 m) on the strip mosaic grid; its stats JSON holds the mosaic transform.

Output: an RGBA Web Mercator COG (WebP), coloured by probability with alpha rising with it, so it can be laid over
the imagery. Same tiling as the imagery COGs, so the map reads it with the same COG reader. Overviews use RMS (GDAL has no MAX for
overviews), which keeps 1-pixel
roads stay visible when zoomed out.

  python scripts/map/build_road_prob_cog.py <road_prob_1_8.png> <roads.stats.json> <out.tif>
"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
import rasterio.shutil as rshutil
from PIL import Image
from rasterio.enums import ColorInterp
from rasterio.transform import Affine

Image.MAX_IMAGE_PIXELS = None
OV = 8


def main():
    png, stats, out = sys.argv[1:4]
    p = np.asarray(Image.open(png)).astype(np.float32) / 255.0
    if p.ndim == 3:
        p = p[..., 0]
    x0, rx, y0, ry = json.loads(Path(stats).read_text())["transform"]
    t = Affine(rx * OV, 0, x0, 0, ry * OV, y0)
    # ramp: deep magenta (low) -> pink -> warm white (high); alpha rises with probability, nothing below 0.06
    stops = np.array([[0.08, 120, 20, 120], [0.3, 255, 61, 129], [0.6, 255, 160, 120], [1.0, 255, 245, 220]], np.float32)
    rgb = np.stack([np.interp(p, stops[:, 0], stops[:, k]) for k in (1, 2, 3)]).astype(np.uint8)
    alpha = (np.clip((p - 0.06) / 0.3, 0, 1) ** 0.7 * 255).astype(np.uint8)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(out).with_suffix(".src.tif")
    with rasterio.open(tmp, "w", driver="GTiff", width=p.shape[1], height=p.shape[0], count=4, dtype="uint8",
                       crs="EPSG:4326", transform=t, tiled=True, compress="DEFLATE", photometric="RGB", alpha="YES") as w:
        w.write(np.concatenate([rgb, alpha[None]]))
        w.colorinterp = [ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.alpha]
    rshutil.copy(str(tmp), out, driver="COG", TILING_SCHEME="GoogleMapsCompatible", BLOCKSIZE=512, COMPRESS="WEBP",
                 QUALITY=85, RESAMPLING="BILINEAR", OVERVIEW_RESAMPLING="RMS", ZOOM_LEVEL_STRATEGY="UPPER",
                 SPARSE_OK="TRUE", NUM_THREADS="ALL_CPUS")
    tmp.unlink()
    with rasterio.open(out) as r:
        print(out, r.width, "x", r.height, r.overviews(1), f"{Path(out).stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
