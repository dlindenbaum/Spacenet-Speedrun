---
title: SpaceNet Cloud-Native Map
emoji: 🛰️
colorFrom: yellow
colorTo: pink
sdk: static
pinned: false
license: cc-by-sa-4.0
short_description: SpaceNet buildings, roads and imagery, no servers
---

# SpaceNet cloud-native map

A static page that streams the [SpaceNet Speedrun](https://github.com/dlindenbaum/Spacenet-Speedrun) building and road
predictions, SpaceNet labels, 0.3 m WorldView-3 imagery and Overture Maps buildings, roads and places. It reads them
straight from Cloud-Optimized GeoTIFF, GeoParquet and PMTiles files in the public dataset
[`Rootkit29/spacenet-speedrun-map-data`](https://huggingface.co/datasets/Rootkit29/spacenet-speedrun-map-data).

This Space only hosts the page and its four small JavaScript modules. Every map byte is an HTTP range request against
the dataset files; there is no tile server, API or database.

* `hf.js`: range requests, signed-URL reuse and byte accounting.
* `cog.js`: a minimal COG reader (TIFF / BigTIFF IFDs, lazily loaded tile index, native WebP decoding).
* `geoparquet.js`: GeoParquet row-group reader (hyparquet) that uses the bbox covering statistics, with a WKB decoder.
* `app.js`: MapLibre + PMTiles basemap, deck.gl layers, viewport streaming, x-ray view.
