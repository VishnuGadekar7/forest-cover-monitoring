#!/usr/bin/env python3
"""
Standalone Forest Detection Comparison Tool
===========================================
Compares raw model predictions against histogram-matched (domain-adapted) predictions
to evaluate geographic domain shift fixes.
"""

import os
import sys
import argparse
import numpy as np
from PIL import Image

try:
    from skimage.exposure import match_histograms
except ImportError:
    print("❌ Error: scikit-image is required. Run: pip install scikit-image")
    sys.exit(1)

# 🚀 Automatically inject the current working directory and parent directory into Python's path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import your existing InferenceService
try:
    from app.services.inference_service import InferenceService
except ImportError as e:
    print(f"❌ Import Error: {e}")
    print("\n💡 Quick Troubleshooting:")
    print("1. Check the exact filename where InferenceService lives inside 'app/services/'.")
    print("   If it is saved as 'app/services/inference_service.py', change the import line above to:")
    print("   from app.services.inference_service import InferenceService")
    sys.exit(1)

def load_image(image_path: str) -> np.ndarray:
    """Loads a TIFF or standard image file into a numpy array (H, W, C)."""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    if image_path.lower().endswith((".tif", ".tiff")):
        try:
            import rasterio
            with rasterio.open(image_path) as src:
                arr = src.read()  # Shape: (C, H, W)
                return np.transpose(arr, (1, 2, 0))  # Convert to (H, W, C)
        except ImportError:
            print("❌ rasterio required for GeoTIFFs. Run: pip install rasterio")
            sys.exit(1)
    else:
        # PNG / JPG fallback
        img = Image.open(image_path)
        return np.array(img)


def calculate_metrics(mask: np.ndarray, resolution_sq_m: float = 100.0) -> dict:
    """
    Calculates forest statistics from a binary numpy mask (0 = Non-Forest, 1 = Forest).
    Default resolution_sq_m = 100 (10m x 10m per pixel for Sentinel-2).
    """
    total_pixels = mask.size
    forest_pixels = int(np.sum(mask > 0))
    non_forest_pixels = total_pixels - forest_pixels
    
    cover_percentage = (forest_pixels / total_pixels) * 100.0
    area_hectares = (forest_pixels * resolution_sq_m) / 10000.0  # 1 Hectare = 10,000 m^2

    return {
        "total_pixels": total_pixels,
        "forest_pixels": forest_pixels,
        "non_forest_pixels": non_forest_pixels,
        "cover_percentage": cover_percentage,
        "area_hectares": area_hectares
    }


def save_mask(mask: np.ndarray, output_path: str):
    """Saves a binary 0/1 mask as a viewable 0/255 PNG image."""
    visual_mask = (mask * 255).astype(np.uint8)
    Image.fromarray(visual_mask).save(output_path)
    print(f"💾 Mask saved to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare Raw vs Histogram-Matched Inference")
    parser.add_argument("--image", "-i", required=True, help="Path to input image (e.g., Jharkhand tile)")
    parser.add_argument("--ref", "-r", required=True, help="Path to reference Amazon image/npy file")
    parser.add_argument("--model", "-m", default="attention_unet", help="Model architecture name")
    parser.add_argument("--threshold", "-t", type=float, default=0.5, help="Sigmoid classification threshold")
    parser.add_argument("--out-dir", "-o", default="./comparison_results", help="Directory to save output masks")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    print("\n🌲 Initializing Forest Detection Comparison Engine...")
    print(f"🔹 Model Architecture: {args.model}")
    print(f"🔹 Confidence Threshold: {args.threshold}")

    # 1. Load Data
    print("\n📂 Loading image datasets...")
    target_img = load_image(args.image)
    
    if args.ref.endswith(".npy"):
        ref_img = np.load(args.ref)
    else:
        ref_img = load_image(args.ref)

    print(f"   Target Image Shape: {target_img.shape} | Max Value: {target_img.max()}")
    print(f"   Reference Image Shape: {ref_img.shape} | Max Value: {ref_img.max()}")

    # 2. Initialize Inference Service
    service = InferenceService(model_name=args.model, threshold=args.threshold)

    # ---------------------------------------------------------
    # RUN 1: Raw Inference (No Adaptation)
    # ---------------------------------------------------------
    print("\n🚀 Running Run 1: Raw Inference (Unmodified Input)...")
    raw_mask = service.predict(target_img, contrast_stretch = True,
        percentile_2_98= False,
        esa_offset_fix = True,
        enable_ndvi_veto = False)
    raw_metrics = calculate_metrics(raw_mask)
    save_mask(raw_mask, os.path.join(args.out_dir, "2run1_raw_mask.png"))

    # ---------------------------------------------------------
    # RUN 2: Domain-Adapted Inference (Histogram Matched)
    # ---------------------------------------------------------
    print("🚀 Running Run 2: Histogram-Matched Inference (Amazon Domain Shift)...")
    # Match histograms channel-by-channel
    matched_img = match_histograms(
        target_img.astype(np.float32), 
        ref_img.astype(np.float32), 
        channel_axis=-1
    )
    
    matched_mask = service.predict(matched_img, contrast_stretch = False,
        percentile_2_98= True,
        esa_offset_fix = True,
        enable_ndvi_veto = False)
    matched_metrics = calculate_metrics(matched_mask)
    save_mask(matched_mask, os.path.join(args.out_dir, "2run2_matched_mask.png"))

    # ---------------------------------------------------------
    # Display Comparison Summary
    # ---------------------------------------------------------
    diff_pixels = matched_metrics["forest_pixels"] - raw_metrics["forest_pixels"]
    diff_pct = matched_metrics["cover_percentage"] - raw_metrics["cover_percentage"]
    diff_ha = matched_metrics["area_hectares"] - raw_metrics["area_hectares"]

    print("\n" + "="*65)
    print("📊 FOREST DETECTION COMPARISON RESULTS")
    print("="*65)
    print(f"{'Metric':<25} | {'Run 1 (Raw)':<15} | {'Run 2 (Matched)':<15}")
    print("-" * 65)
    print(f"{'Total Pixels Evaluated':<25} | {raw_metrics['total_pixels']:<15,d} | {matched_metrics['total_pixels']:<15,d}")
    print(f"{'Forest Pixels Detected':<25} | {raw_metrics['forest_pixels']:<15,d} | {matched_metrics['forest_pixels']:<15,d}")
    print(f"{'Forest Cover (%)':<25} | {raw_metrics['cover_percentage']:<14.2f}% | {matched_metrics['cover_percentage']:<14.2f}%")
    print(f"{'Estimated Area (Hectares)':<25} | {raw_metrics['area_hectares']:<15.2f} | {matched_metrics['area_hectares']:<15.2f}")
    print("-" * 65)
    
    if diff_pixels > 0:
        print(f"💡 IMPACT: Histogram matching unlocked an additional +{diff_pct:.2f}% forest cover")
        print(f"           (+{diff_pixels:,d} pixels / +{diff_ha:.2f} hectares detected).")
    elif diff_pixels < 0:
        print(f"💡 IMPACT: Histogram matching became more conservative, reducing detected cover by {diff_pct:.2f}%")
        print(f"           ({diff_pixels:,d} pixels / {diff_ha:.2f} hectares).")
    else:
        print("💡 IMPACT: No change observed between raw and matched distributions.")
    print("="*65 + "\n")


if __name__ == "__main__":
    main()