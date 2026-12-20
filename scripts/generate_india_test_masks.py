import os, numpy as np, rasterio
from app.services.inference_service import InferenceService

OUT = r"D:\TY\sem-2\PDL-3\gis\dataset\presentation"
THRESHOLD = 0.6

svc = InferenceService(model_name="unetpp_attn", threshold=THRESHOLD)

tiles = sorted(
    f for f in os.listdir(OUT)
    if f.startswith("IN_") and f.endswith(".tif") and not f.endswith("_mask.tif")
)

results = []
for name in tiles:
    src_path = os.path.join(OUT, name)
    mask_name = name.replace(".tif", "_mask.tif")
    out_path = os.path.join(OUT, mask_name)
    if os.path.exists(out_path):
        print(f"EXISTS {mask_name}")
        continue
    with rasterio.open(src_path) as src:
        arr = np.transpose(src.read(), (1, 2, 0)).astype(np.float32)
    mask = svc.predict(arr)
    profile = src.profile.copy()
    profile.update(count=1, dtype=rasterio.uint8, nodata=0, compress="lzw", driver="GTiff")
    with rasterio.open(out_path, "w", **profile) as dst:
        dst.write(mask.astype(rasterio.uint8), 1)
    forest_pct = 100.0 * (mask == 1).mean()
    results.append((name, forest_pct))
    print(f"{name:45s} forest={forest_pct:6.2f}%")

print("\n===== SUMMARY (threshold=0.6) =====")
for name, pct in results:
    print(f"  {name:45s} {pct:6.2f}%")
