import os, numpy as np, rasterio
from app.services.inference_service import InferenceService

OUT = r"D:\TY\sem-2\PDL-3\gis\dataset\presentation"
THRESHOLD = 0.6
svc = InferenceService(model_name="unetpp_attn", threshold=THRESHOLD)

PAIRS = [
    "hasdeo_aranya",
    "kanha_np",
    "sundarbans",
    "meghalaya",
    "western_ghats_goa",
    "arunachal",
]

for name in PAIRS:
    t1_path = os.path.join(OUT, f"{name}_T1.tif")
    t2_path = os.path.join(OUT, f"{name}_T2.tif")
    if not (os.path.exists(t1_path) and os.path.exists(t2_path)):
        print(f"SKIP {name}: missing T1/T2")
        continue

    results = {}
    for tag, path in [("T1", t1_path), ("T2", t2_path)]:
        mask_path = os.path.join(OUT, f"{name}_{tag}_mask.tif")
        with rasterio.open(path) as src:
            arr = np.transpose(src.read(), (1, 2, 0)).astype(np.float32)
            profile = src.profile.copy()
        mask = svc.predict(arr)
        profile.update(count=1, dtype=rasterio.uint8, nodata=0, compress="lzw", driver="GTiff")
        with rasterio.open(mask_path, "w", **profile) as dst:
            dst.write(mask.astype(rasterio.uint8), 1)
        forest_pct = 100.0 * (mask == 1).mean()
        results[tag] = forest_pct
        print(f"  {name}_{tag}.tif -> forest={forest_pct:.2f}%")

    f1, f2 = results["T1"], results["T2"]
    print(f"  => {name}: forest change {f1:.2f}% -> {f2:.2f}% ({f2-f1:+.2f} pp)")
    print()

print("DONE — pair masks saved to", OUT)
