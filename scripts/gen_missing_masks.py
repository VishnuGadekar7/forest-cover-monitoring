import os, numpy as np, rasterio
from app.services.inference_service import InferenceService

OUT = r"D:\TY\sem-2\PDL-3\gis\dataset\presentation"
THRESHOLD = 0.6
svc = InferenceService(model_name="unetpp_attn", threshold=THRESHOLD)

missing = [
    "AMAZON.tif",
    "IN_fore_03_sundarbans_mangrove_v2.tif",
    "IN_fore_06_andaman_tropical.tif",
    "IN_fore_06_andaman_tropical_v2.tif",
    "IN_fore_08_aravalli_thorn.tif",
    "IN_neg_02_rann_of_kutch.tif",
    "IN_neg_03_ladakh_cold_desert.tif",
    "IN_neg_04_deccan_bare_rock.tif",
    "IN_neg_05_punjab_cropland.tif",
    "IN_neg_06_mumbai_urban.tif",
    "IN_neg_07_delhi_urban.tif",
    "UTTARAKHAND_SNOW_COVER.tif",
    "large_image.tif",
    "western_ghats_goa_T1.tif",
    "western_ghats_goa_T2.tif",
]

for name in missing:
    src_path = os.path.join(OUT, name)
    mask_path = os.path.join(OUT, name.replace(".tif", "_mask.tif"))
    if os.path.exists(mask_path):
        print(f"skip (exists) {name}")
        continue
    with rasterio.open(src_path) as src:
        arr = np.transpose(src.read(), (1, 2, 0)).astype(np.float32)
        profile = src.profile.copy()
    mask = svc.predict(arr)
    profile.update(count=1, dtype=rasterio.uint8, nodata=0, compress="lzw", driver="GTiff")
    with rasterio.open(mask_path, "w", **profile) as dst:
        dst.write(mask.astype(rasterio.uint8), 1)
    print(f"{name:45s} forest={100.0*(mask==1).mean():.2f}%")

print("\nDONE — all missing masks regenerated")
