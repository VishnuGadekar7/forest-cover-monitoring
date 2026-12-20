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
DATE = "2025-02-15"  # dry season - forests distinct from bare earth

REGIONS = [
    # ── FOREST regions ──────────────────────────────────────────────
    ("IN_fore_01_kerala_evergreen",   10.10, 76.50),   # Western Ghats evergreen
    ("IN_fore_02_arunachal_broadleaf", 27.50, 95.50),   # Eastern Himalaya broadleaf
    ("IN_fore_03_sundarbans_mangrove", 22.00, 89.00),   # Sundarbans mangrove
    ("IN_fore_04_mp_sal_forest",        23.00, 78.50),   # Central India sal/teak
    ("IN_fore_05_meghalaya_subtrop",    25.50, 91.50),   # Meghalaya subtropical
    ("IN_fore_06_andaman_tropical",     11.50, 92.50),   # Andaman tropical
    ("IN_fore_07_uttarakhand_temperate",30.20, 79.50),   # Himalayan temperate/conifer
    ("IN_fore_08_aravalli_thorn",       26.50, 73.50),   # Aravalli dry thorn
    ("IN_fore_09_mizoram_bamboo",       23.20, 92.80),   # Mizoram bamboo/tropical
    ("IN_fore_10_western_ghats_karnataka", 14.50, 75.50),# Western Ghats Karnataka
    # ── NEGATIVE / NON-FOREST regions ───────────────────────────────
    ("IN_neg_01_thar_desert",           27.50, 71.00),   # Thar desert
    ("IN_neg_02_rann_of_kutch",         23.50, 69.50),   # Rann of Kutch salt desert
    ("IN_neg_03_ladakh_cold_desert",    34.00, 77.50),   # Ladakh cold desert/barren
    ("IN_neg_04_deccan_bare_rock",      15.50, 76.50),   # Deccan plateau bare rock
    ("IN_neg_05_punjab_cropland",       30.80, 75.50),   # Indo-Gangetic cropland
    ("IN_neg_06_mumbai_urban",          19.10, 72.90),   # Mumbai built-up
    ("IN_neg_07_delhi_urban",           28.60, 77.20),   # Delhi built-up
    ("IN_neg_08_chennai_coastal",       13.10, 80.30),   # Chennai coastal/urban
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
        print(f"  NO SCENE near {date_str} for ({lat}, {lon})")
        return False
    cc = scene.properties.get("eo:cloud_cover", 0)
    print(f"  Scene {scene.id} | cloud {cc:.1f}% | {scene.datetime}")
    srcs = [rasterio.open(scene.assets[b].href) for b in BANDS.values()]
    src_transform = srcs[0].transform
    src_crs = srcs[0].crs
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

ok = 0
for name, lat, lon in REGIONS:
    print(f"[{name}] ({lat:.2f}, {lon:.2f})")
    out_path = os.path.join(OUT, f"{name}.tif")
    if os.path.exists(out_path):
        print("  exists, skipping")
        ok += 1
        continue
    try:
        if download_tile(catalog, lon, lat, DATE, out_path):
            ok += 1
    except Exception as e:
        print(f"  ERROR: {e}")
    time.sleep(1.0)  # be polite to Planetary Computer

print(f"\nDownloaded {ok}/{len(REGIONS)} tiles to {OUT}")
