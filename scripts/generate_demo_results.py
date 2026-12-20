import os, numpy as np, rasterio
from rasterio.io import MemoryFile
from app.services.inference_service import InferenceService

OUT = r"D:\TY\sem-2\PDL-3\gis\dataset\presentation"
THRESHOLD = 0.6  # stricter than default 0.5 to reduce over-prediction

svc = InferenceService(model_name="unetpp_attn", threshold=THRESHOLD)

pairs = [
    ("hasdeo_2024_11.tif", "hasdeo_2024_11_mask.tif"),
    ("hasdeo_2025_03.tif", "hasdeo_2025_03_mask.tif"),
    ("pune_2025-02-27-3.tif", "pune_2025-02-27-3_mask.tif"),
    ("pune_2026-03-04-3.tif", "pune_2026-03-04-3_mask.tif"),
    ("ROHTANG_PASS_2025.tif", "ROHTANG_PASS_2025_mask.tif"),
    ("ROHTANG_PASS_2026.tif", "ROHTANG_PASS_2026_mask.tif"),
]

for src_name, mask_name in pairs:
    src_path = os.path.join(OUT, src_name)
    if not os.path.exists(src_path):
        print(f"SKIP (missing): {src_name}")
        continue
    with rasterio.open(src_path) as src:
        arr = np.transpose(src.read(), (1, 2, 0)).astype(np.float32)
    mask = svc.predict(arr)
    out_path = os.path.join(OUT, mask_name)
    with rasterio.open(src_path) as src:
        profile = src.profile.copy()
    profile.update(count=1, dtype=rasterio.uint8, nodata=0, compress="lzw",
                   driver="GTiff")
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(mask.astype(rasterio.uint8), 1)
    forest_pct = 100.0 * (mask == 1).mean()
    print(f"{src_name:35s} -> {mask_name:35s} forest={forest_pct:.1f}%")

print("\nDONE — masks saved to", OUT)
