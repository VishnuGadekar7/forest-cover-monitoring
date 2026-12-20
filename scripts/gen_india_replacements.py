import os, numpy as np, rasterio
from app.services.inference_service import InferenceService

OUT = r"D:\TY\sem-2\PDL-3\gis\dataset\presentation"
THRESHOLD = 0.6
svc = InferenceService(model_name="unetpp_attn", threshold=THRESHOLD)

def check_and_predict(name):
    src_path = os.path.join(OUT, name)
    mask_path = os.path.join(OUT, name.replace(".tif", "_mask.tif"))
    if os.path.exists(mask_path):
        print(f"skip (mask exists) {name}")
        return
    with rasterio.open(src_path) as src:
        arr = np.transpose(src.read(), (1, 2, 0)).astype(np.float32)
        profile = src.profile.copy()
    red, green, blue, nir = arr[0], arr[1], arr[2], arr[3]
    valid = (arr > 0).all(axis=0)
    ndvi = (nir - red) / (nir + red + 1e-6)
    ndvi_v = ndvi[valid]
    print(f"  {name}: valid={100*valid.mean():.0f}% meanNDVI={ndvi_v.mean():.2f} pct_ndvi>0.3={100*(ndvi_v>0.3).mean():.1f}%")
    if valid.mean() < 0.5:
        print(f"    SKIP model (mostly water/nodata)")
        return
    mask = svc.predict(arr)
    profile.update(count=1, dtype=rasterio.uint8, nodata=0, compress="lzw", driver="GTiff")
    with rasterio.open(mask_path, "w", **profile) as dst:
        dst.write(mask.astype(rasterio.uint8), 1)
    print(f"    -> mask forest={100.0*(mask==1).mean():.2f}%")

print("=== Replacement forest tiles ===")
for name in ["IN_fore_01_kerala_evergreen_v2.tif", "IN_fore_03_sundarbans_mangrove_v2.tif", "IN_fore_06_andaman_tropical_v2.tif"]:
    check_and_predict(name)

print("\n=== Mizoram at 0.5 vs 0.6 ===")
for th in [0.6, 0.5]:
    svc2 = InferenceService(model_name="unetpp_attn", threshold=th)
    name = "IN_fore_09_mizoram_bamboo.tif"
    with rasterio.open(os.path.join(OUT, name)) as src:
        arr = np.transpose(src.read(), (1, 2, 0)).astype(np.float32)
    mask = svc2.predict(arr)
    print(f"  th={th} forest={100.0*(mask==1).mean():.2f}%")

print("\nDONE")
