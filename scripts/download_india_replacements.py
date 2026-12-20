import os, rasterio
from rasterio.windows import Window
import pystac_client
import planetary_computer
import numpy as np

OUT = r"D:\TY\sem-2\PDL-3\gis\dataset\presentation"
os.makedirs(OUT, exist_ok=True)

CATALOG_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
BANDS = {"Red": "B04", "Green": "B03", "Blue": "B02", "NIR": "B08"}
CLOUD_COVER_MAX = 30
TARGET = 512
DATE = "2025-02-15"

# Replacements for ocean tiles — inland forest
REGIONS = [
    ("IN_fore_01_kerala_evergreen_v2.tif",   10.70, 77.00),   # Kerala inland Western Ghats (Wayanad)
    ("IN_fore_03_sundarbans_mangrove_v2.tif", 22.30, 88.80),   # Sundarbans forest interior
    ("IN_fore_06_andaman_tropical_v2.tif",   11.80, 92.75),   # Andaman interior forest
]

def find_scene(catalog, lon, lat, date_str):
    d = np.datetime64(date_str)
    start = str(np.datetime64(d) - np.timedelta64(15, 'D'))
    end = str(np.datetime64(d) + np.timedelta64(15, 'D'))
    search = catalog.search(
        collections=["sentinel-2-l2a"],
        bbox=[lon - 0.05, lat - 0.05, lon + 0.05, lat + 0.05],
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": CLOUD_COVER_MAX}},
    )
    items = list(search.items())
    if not items:
        return None
    def score(it):
        dt = abs((np.datetime64(it.datetime) - d).astype('timedelta64[D]').astype(int))
        return (dt, float(it.properties.get("eo:cloud_cover", 100)))
    items.sort(key=score)
    return items[0]

def download_tile(catalog, lon, lat, date_str, out_path):
    scene = find_scene(catalog, lon, lat, date_str)
    if scene is None:
        print(f"  NO SCENE for {out_path}")
        return False
    cc = scene.properties.get("eo:cloud_cover", 0)
    print(f"  Scene {scene.id} | cloud {cc:.1f}%")
    srcs = [rasterio.open(scene.assets[b].href) for b in BANDS.values()]
    src_transform = srcs[0].transform; src_crs = srcs[0].crs
    width = srcs[0].width; height = srcs[0].height
    inv_transform = ~src_transform
    col_float, row_float = inv_transform * (lon, lat)
    col_center = int(round(col_float)); row_center = int(round(row_float))
    HALF = TARGET // 2
    col_start = max(0, min(width - TARGET, col_center - HALF))
    row_start = max(0, min(height - TARGET, row_center - HALF))
    window = Window(col_start, row_start, TARGET, TARGET)
    arrays = [src.read(1, window=window).astype(np.uint16) for src in srcs]
    for src in srcs: src.close()
    stack = np.stack(arrays, axis=0)
    window_transform = rasterio.windows.transform(window, src_transform)
    meta = {"driver": "GTiff", "height": TARGET, "width": TARGET, "count": 4, "dtype": "uint16",
            "crs": src_crs, "transform": window_transform, "compress": "lzw"}
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(stack)
        for idx, name in enumerate(BANDS.keys(), start=1):
            dst.set_band_description(idx, name)
    print(f"    saved {os.path.basename(out_path)}")
    return True

catalog = pystac_client.Client.open(CATALOG_URL, modifier=planetary_computer.sign_inplace)
for name, lat, lon in REGIONS:
    out_path = os.path.join(OUT, name)
    print(f"[{name}] ({lat:.2f}, {lon:.2f})")
    download_tile(catalog, lon, lat, DATE, out_path)

print("\nDONE")
