import os, time, rasterio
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

# Forest pairs: (name, lat, lon, T1_date, T2_date)
PAIRS = [
    ("hasdeo_aranya",     22.82, 82.82, "2024-01-15", "2025-03-15"),   # MP - deforestation hotspot
    ("kanha_np",          22.35, 80.60, "2024-02-01", "2025-03-01"),   # MP - sal forest
    ("sundarbans",        22.00, 89.00, "2024-01-10", "2025-02-10"),   # WB - mangrove
    ("meghalaya",         25.50, 91.50, "2024-02-10", "2025-02-20"),   # Meghalaya - subtropical
    ("western_ghats_goa", 15.30, 74.00, "2024-01-20", "2025-02-25"),   # Goa - evergreen
    ("arunachal",         27.80, 95.80, "2024-02-15", "2025-03-05"),   # Arunachal - broadleaf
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
        print(f"  NO SCENE for {os.path.basename(out_path)} ({date_str})")
        return False
    cc = scene.properties.get("eo:cloud_cover", 0)
    print(f"  Scene {scene.id} | cloud {cc:.1f}% | {scene.datetime}")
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

ok = 0; total = 0
for name, lat, lon, d1, d2 in PAIRS:
    print(f"[{name}] ({lat:.2f}, {lon:.2f})  T1={d1}  T2={d2}")
    for tag, date in [("T1", d1), ("T2", d2)]:
        total += 1
        out_path = os.path.join(OUT, f"{name}_{tag}.tif")
        if os.path.exists(out_path):
            print(f"  {tag}: exists, skipping")
            ok += 1
            continue
        try:
            if download_tile(catalog, lon, lat, date, out_path):
                ok += 1
        except Exception as e:
            print(f"  {tag}: ERROR: {e}")
        time.sleep(1.0)

print(f"\nDownloaded {ok}/{total} tiles to {OUT}")
