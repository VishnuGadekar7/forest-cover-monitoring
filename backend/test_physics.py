#!/usr/bin/env python3
"""
test_physics.py — Diagnostic Version
Prints exact class counts and test probabilities to debug black outputs.
"""

import os
import sys
import numpy as np
from PIL import Image

current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

try:
    from app.services.inference_service import InferenceService
    import rasterio
except ImportError as e:
    print(f"❌ Import Error: {e}")
    sys.exit(1)

def load_tiff(path: str) -> np.ndarray:
    with rasterio.open(path) as src:
        arr = src.read()
        return np.transpose(arr, (1, 2, 0))

def main():
    img_path = r"D:/TY/sem-2/PDL-3/gis/dataset/INDIA_J&K_SNOW_512x512_2025/INDIA_J&K_SNOW_2025.tif"
    out_path = os.path.join(current_dir, "physics_test_output.png")

    if not os.path.exists(img_path):
        print(f"❌ Could not find image at {img_path}")
        sys.exit(1)

    print("📂 Loading Jharkhand test tile...")
    arr = load_tiff(img_path)
    print(f"   Shape: {arr.shape} | Min DN: {arr.min()} | Max DN: {arr.max()}")

    # Lowering threshold to 0.35 helps the Amazon-trained model detect Jharkhand canopy
    print("\n🚀 Initializing InferenceService (trans_unet | threshold=0.35)...")
    service = InferenceService(model_name="trans_unet", threshold=0.35)

    print("\n⚙️ Running multi-class extraction...")
    # Re-enabling contrast_stretch=True so the TransUNet gets the visual range it expects
    raw_mask = service.predict(
        arr, 
        detect_snow_clouds=True,
        contrast_stretch=False,  # Changed to True to help model see forest
		percentile_2_98=True,
		esa_offset_fix=True,
        enable_ndvi_veto=True,
        band_order="RGBN"
    )

    # ── DIAGNOSTIC LOGGING ──
    total_pix = raw_mask.size
    bg_pix = np.sum(raw_mask == 0)
    forest_pix = np.sum(raw_mask == 1)
    cloud_pix = np.sum(raw_mask == 3)
    water_pix = np.sum(raw_mask == 4)
    snow_pix = np.sum(raw_mask == 2)

    print("\n" + "="*50)
    print("📊 PIXEL BREAKDOWN REPORT")
    print("="*50)
    print(f"⬛ Background (0): {bg_pix:,} ({bg_pix/total_pix:.1%})")
    print(f"🟩 Forest     (1): {forest_pix:,} ({forest_pix/total_pix:.1%})")
    print(f"🟦 Water      (4): {water_pix:,} ({water_pix/total_pix:.1%})")
    print(f"🩵 Snow       (2): {snow_pix:,} ({snow_pix/total_pix:.1%})")
    print(f"🟥 Clouds     (3): {cloud_pix:,} ({cloud_pix/total_pix:.1%})")
    print("="*50)

    print("\n🎨 Colorizing and saving mask...")
    rgb_out = service.colorize_mask(raw_mask)
    Image.fromarray(rgb_out).save(out_path)
    print(f"✅ Saved to: {out_path}\n")

if __name__ == "__main__":
    main()