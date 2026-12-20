import os, numpy as np, rasterio

OUT = r"D:\TY\sem-2\PDL-3\gis\dataset\presentation"
removed = []
kept = []

for f in sorted(os.listdir(OUT)):
    if not f.endswith(".tif") or f.endswith(".aux.xml"):
        continue
    p = os.path.join(OUT, f)
    try:
        with rasterio.open(p) as src:
            arr = src.read().astype(np.float32)
        valid = (arr > 0).all(axis=0)
        pct = 100.0 * valid.mean()
        if pct == 0.0:
            removed.append((f, pct))
            os.remove(p)
            # also remove aux if present
            aux = p + ".aux.xml"
            if os.path.exists(aux):
                os.remove(aux)
        else:
            kept.append((f, round(pct, 1)))
    except Exception as e:
        print(f"ERROR reading {f}: {e}")

print(f"REMOVED {len(removed)} missing-data image(s):")
for f, pct in removed:
    print(f"  {f}  valid={pct}%")

print(f"\nKEPT {len(kept)} valid image(s):")
for f, pct in kept:
    tag = "MASK" if f.endswith("_mask.tif") else "img"
    print(f"  {tag:5s} {f:55s} valid={pct}%")
