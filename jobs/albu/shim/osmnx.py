"""Stand-in for osmnx, of which albu's mask tool uses one function. osmnx (2018, 0.6) needs networkx >= 2 at import
today while his graph code needs networkx 1.11; `project_gdf` is reproduced as osmnx implements it: UTM zone from
the mean longitude of the geometries, WGS84."""
import math


def project_gdf(gdf, to_latlong=False):
    avg_lon = gdf["geometry"].unary_union.centroid.x
    zone = int(math.floor((avg_lon + 180) / 6.0) + 1)
    return gdf.to_crs("+proj=utm +zone={} +ellps=WGS84 +datum=WGS84 +units=m +no_defs".format(zone))
