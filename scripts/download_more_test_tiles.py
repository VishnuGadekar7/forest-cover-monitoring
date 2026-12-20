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
DATE = "2025-02-15"

# (name, lat, lon, type_label)  type_label: FOREST or NONFOREST
REGIONS = [
    # ── FOREST ─────────────────────────────────────────────────────
    ("new_fore_01_assam_tropical",      26.50, 92.00, "FOREST"),      # Assam tropical evergreen
    ("new_fore_02_odisha_sal",          22.00, 84.50, "FOREST"),      # Odisha sal forest
    ("new_fore_03_goa_mangrove",        15.20, 74.00, "FOREST"),      # Goa mangrove coast
    ("new_fore_04_himachal_pine",       32.20, 77.20, "FOREST"),      # Himachal pine/conifer
    ("new_fore_05_telangana_teak",      18.50, 79.50, "FOREST"),      # Telangana teak/dry deciduous
    ("new_fore_06_nagaland_jhum",       25.80, 94.00, "FOREST"),      # Nagaland secondary forest
    ("new_fore_07_kerala_plantation",   10.00, 76.80, "FOREST"),      # Kerala tea/plantation edge
    ("new_fore_08_rajasthan_scrub",     25.50, 73.50, "FOREST"),      # Rajasthan dry scrub forest
    ("new_fore_09_sikkim_alpine",       27.50, 88.50, "FOREST"),      # Sikkim sub-alpine forest
    ("new_fore_10_maharashtra_teak",    19.50, 74.00, "FOREST"),      # Maharashtra teak
    # ── NON-FOREST ─────────────────────────────────────────────────
    ("new_neg_01_gujarat_saltpan",      23.00, 70.50, "NONFOREST"),   # Gujarat salt pans
    ("new_neg_02_haryana_cropland",     29.00, 76.50, "NONFOREST"),   # Haryana intensive cropland
    ("new_neg_03_bangalore_urban",      12.90, 77.60, "NONFOREST"),   # Bangalore built-up
    ("new_neg_04_chennai_urban",        13.00, 80.20, "NONFOREST"),   # Chennai coastal urban
    ("new_neg_05_kolkata_urban",        22.50, 88.40, "NONFOREST"),   # Kolkata built-up
    ("new_neg_06_jaisalmer_desert",     26.80, 71.00, "NONFOREST"),   # Jaisalmer sand desert
    ("new_neg_07_spiti_barren",         32.50, 78.00, "NONFOREST"),   # Spiti barren cold desert
    ("new_neg_08_deccan_rocky",         16.00, 77.50, "NONFOREST"),   # Deccan rocky plateau
    ("new_neg_09_goa_beach",            15.50, 73.80, "NONFOREST"),   # Goa beach/sand
    ("new_neg_10_kutch_grassland",      23.50, 69.00, "NONFOREST"),   # Kutch grassland/bare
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

def download_and_validate(catalog, lon, lat, date_str, out_path):
    scene = find_scene(catalog, lon, lat, date_str)
    if scene is None:
        print(f"  NO SCENE for {os.path.basename(out_path)} ({date_str})")
        return False, 0.0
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
    # VALIDATE before writing: must have real data
    valid = (stack > 0).all(axis=0)
    pct = 100.0 * valid.mean()
    if pct < 50.0:
        print(f"  REJECTED: only {pct:.1f}% valid pixels (ocean/nodata/tile edge)")
        return False, pct
    with rasterio.open(out_path, "w", **meta) as dst:
        dst.write(stack)
        for idx, name in enumerate(BANDS.keys(), start=1):
            dst.set_band_description(idx, name)
    print(f"    SAVED {os.path.basename(out_path)}  valid={pct:.1f}%")
    return True, pct

catalog = pystac_client.Client.open(CATALOG_URL, modifier=planetary_computer.sign_inplace)

ok = 0; rejected = 0
for name, lat, lon, rtype in REGIONS:
    out_path = os.path.join(OUT, f"{name}.tif")
    if os.path.exists(out_path):
        print(f"[{name}] ({lat:.2f}, {lon:.2f}) [{rtype}] — exists, skipping")
        ok += 1
        continue
    print(f"[{name}] ({lat:.2f}, {lon:.2f}) [{rtype}]")
    try:
        success, pct = download_and_validate(catalog, lon, lat, DATE, out_path)
        if success:
            ok += 1
        else:
            rejected += 1
    except Exception as e:
        print(f"  ERROR: {e}")
        rejected += 1
    time.sleep(1.0)

print(f"\nDownloaded {ok}/{len(REGIONS)} tiles, rejected {rejected} (insufficient data)")
