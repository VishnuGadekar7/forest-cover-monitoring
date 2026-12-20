import os, numpy as np, rasterio
from app.services.inference_service import InferenceService

OUT = r"D:\TY\sem-2\PDL-3\gis\dataset\presentation"
THRESHOLD = 0.6
svc = InferenceService(model_name="unetpp_attn", threshold=THRESHOLD)

def gen(names):
    for name in names:
        src_path = os.path.join(OUT, name)
        mask_path = os.path.join(OUT, name.replace(".tif", "_mask.tif"))
        if os.path.exists(mask_path):
            print(f"skip {name}")
            continue
        with rasterio.open(src_path) as src:
            arr = np.transpose(src.read(), (1, 2, 0)).astype(np.float32)
            profile = src.profile.copy()
        mask = svc.predict(arr)
        profile.update(count=1, dtype=rasterio.uint8, nodata=0, compress="lzw", driver="GTiff")
        with rasterio.open(mask_path, "w", **profile) as dst:
            dst.write(mask.astype(rasterio.uint8), 1)
        print(f"{name:45s} forest={100.0*(mask==1).mean():.2f}%")

if __name__ == "__main__":
    import sys
    idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    alltiles = sorted(f for f in os.listdir(OUT) if f.startswith("IN_") and f.endswith(".tif") and not f.endswith("_mask.tif"))
    batch = alltiles[idx*5:(idx+1)*5]
    print(f"Batch {idx}: {len(batch)} tiles")
    gen(batch)
