import os, numpy as np, rasterio

OUT = r"D:\TY\sem-2\PDL-3\gis\dataset\presentation"

# Gather kept source images (4-band) and existing masks (1-band)
images = []
masks = set()
for f in sorted(os.listdir(OUT)):
    if not f.endswith(".tif") or f.endswith(".aux.xml"):
        continue
    p = os.path.join(OUT, f)
    with rasterio.open(p) as src:
        count = src.count
    if count == 4:
        images.append(f)
    elif count == 1:
        masks.add(f)

print("=== Source images (4-band) — checking valid pixels ===")
bad_images = []
for f in sorted(images):
    p = os.path.join(OUT, f)
    with rasterio.open(p) as src:
        arr = src.read().astype(np.float32)
    valid = (arr > 0).all(axis=0)
    pct = 100.0 * valid.mean()
    status = "OK" if pct > 0 else "MISSING DATA"
    if pct == 0:
        bad_images.append(f)
    print(f"  {status:13s} {f:55s} valid={pct:.1f}%")

print(f"\n=== Masks missing for kept images ===")
missing_masks = []
for img in images:
    if img in bad_images:
        continue
    base = img.replace(".tif", "")
    m1 = base + "_mask.tif"
    if m1 not in masks:
        missing_masks.append(m1)
        print(f"  NO MASK: {m1}")

print(f"\nSUMMARY: {len(images)} source images, {len(bad_images)} bad, {len(missing_masks)} missing masks")
