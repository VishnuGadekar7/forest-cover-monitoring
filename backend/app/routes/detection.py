"""
Detection Route — POST /api/v1/detect-change
==============================================
Orchestrates the complete forest change detection pipeline cleanly and without redundancy.
"""

import io
import os
import uuid
import json
import shutil
import tempfile
import logging
import numpy as np
import rasterio
from rasterio.io import MemoryFile
import rasterio.errors
import rasterio.transform
from fastapi import APIRouter, File, UploadFile, HTTPException, status, Form
from PIL import Image

from app.schemas.detection import ChangeDetectionResponse
from app.schemas.stac_query import STACQueryRequest
from app.services.tiling import split_array_into_tiles, stitch_mask_tiles, stream_tiles_from_disk
from app.services.inference_service import InferenceService
from app.services.change_detection import generate_change_map, change_map_to_pil
from app.services.stac_service import STACService
from app.utils.metrics import compute_statistics
from app.utils.visualization import save_image, save_mask_as_image

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_PIXEL_LIMIT = 50_000_000
_stac_service = STACService()

# ── Shared Core Processing Helpers ────────────────────────────────────────────

def run_pipeline(
    task_id: str,
    arr_t1: np.ndarray,
    arr_t2: np.ndarray,
    inference: InferenceService,
    inf_kwargs: dict
) -> ChangeDetectionResponse:
    """Consolidated pipeline execution shared across all API endpoints."""
    h_t1, w_t1 = arr_t1.shape[:2]
    h_t2, w_t2 = arr_t2.shape[:2]

    # Sliding Window Inference
    tiles_t1 = split_array_into_tiles(arr_t1, tile_size=512)
    pred_t1 = [(spec, inference.predict(tile, **inf_kwargs)) for spec, tile in tiles_t1]
    mask_t1 = stitch_mask_tiles(pred_t1, (h_t1, w_t1))

    tiles_t2 = split_array_into_tiles(arr_t2, tile_size=512)
    pred_t2 = [(spec, inference.predict(tile, **inf_kwargs)) for spec, tile in tiles_t2]
    mask_t2 = stitch_mask_tiles(pred_t2, (h_t2, w_t2))

    # Branch: Multi-Class Categorical vs Binary Mode
    if inf_kwargs.get("detect_snow_clouds", False):
        rgb_mask_t1 = inference.colorize_mask(mask_t1)
        rgb_mask_t2 = inference.colorize_mask(mask_t2)
        change_pil = Image.fromarray(create_multi_class_change_map(mask_t1, mask_t2))

        # Stats purely on Class 1 (Forest)
        stats = compute_statistics((mask_t1 == 1).astype(np.uint8), (mask_t2 == 1).astype(np.uint8))

        _, change_map_url = save_image(change_pil, "hybrid_change", task_id)
        _, mask_t1_url    = save_image(Image.fromarray(rgb_mask_t1), "hybrid_mask_t1", task_id)
        _, mask_t2_url    = save_image(Image.fromarray(rgb_mask_t2), "hybrid_mask_t2", task_id)
    else:
        # STRICT BINARY CHANGE MAP (Forces Red, Green, White, and Black - No Blue!)
        h, w = mask_t1.shape
        strict_change_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        strict_change_rgb[(mask_t1 == 1) & (mask_t2 == 0)] = [239, 68, 68]  # Loss (Red)
        strict_change_rgb[(mask_t1 == 0) & (mask_t2 == 1)] = [34, 197, 94]  # Gain (Green)
        strict_change_rgb[(mask_t1 == 1) & (mask_t2 == 1)] = [255, 255, 255] # Stable (White)

        # STRICT BINARY MASKS (Forces Green Forest, Black Ground)
        strict_mask_t1_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        strict_mask_t1_rgb[mask_t1 == 1] = [34, 197, 94]
        
        strict_mask_t2_rgb = np.zeros((h, w, 3), dtype=np.uint8)
        strict_mask_t2_rgb[mask_t2 == 1] = [34, 197, 94]

        stats = compute_statistics(mask_t1, mask_t2)

        _, change_map_url = save_image(Image.fromarray(strict_change_rgb), "change", task_id)
        _, mask_t1_url    = save_image(Image.fromarray(strict_mask_t1_rgb), "mask_t1", task_id)
        _, mask_t2_url    = save_image(Image.fromarray(strict_mask_t2_rgb), "mask_t2", task_id)

    # Extract dynamic band order
    b_order = inf_kwargs.get("band_order", "RGBN")
    _, image_t1_url = save_image(Image.fromarray(prep_for_pil(arr_t1, b_order)), "input_t1", task_id)
    _, image_t2_url = save_image(Image.fromarray(prep_for_pil(arr_t2, b_order)), "input_t2", task_id)

    return ChangeDetectionResponse(
        **stats,
        id=task_id,
        change_map_url=change_map_url,
        mask_t1_url=mask_t1_url,
        mask_t2_url=mask_t2_url,
        image_t1_url=image_t1_url,
        image_t2_url=image_t2_url,
    )

def validate_image_dimensions_safe(image_t1: UploadFile, image_t2: UploadFile, task_id: str) -> None:
    dimensions, spatial_meta = [], {"crs_wkt": None, "transform": []}
    
    for idx, upload_file in enumerate([image_t1, image_t2]):
        filename = (upload_file.filename or "unknown.jpg").lower()
        
        try:
            # 1. Read the ENTIRE file cleanly into RAM
            upload_file.file.seek(0)
            file_bytes = upload_file.file.read()
            
            if filename.endswith((".tif", ".tiff")):
                # 2. Use Rasterio's native MemoryFile
                with MemoryFile(file_bytes) as memfile:
                    with memfile.open() as src:
                        h, w = src.height, src.width
                        if idx == 0:
                            spatial_meta["crs_wkt"] = src.crs.to_wkt() if src.crs else None
                            spatial_meta["transform"] = list(src.transform)[:6]
            else:
                with Image.open(io.BytesIO(file_bytes)) as img:
                    w, h = img.size
                    
            if h * w > MAX_PIXEL_LIMIT:
                raise HTTPException(status_code=413, detail="Image exceeds 50M pixel limit.")
            
            dimensions.append((w, h))
        
        except HTTPException:
            raise
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"Invalid image format or corrupted file: {e}")
        finally:
            upload_file.file.seek(0)

    if dimensions[0] != dimensions[1]:
        raise HTTPException(status_code=400, detail="Images must share identical pixel dimensions.")

    spatial_meta.update({
        "transform": spatial_meta["transform"] or list(rasterio.transform.Affine.identity())[:6], 
        "width": dimensions[0][0], 
        "height": dimensions[0][1]
    })
    
    os.makedirs("static/metadata", exist_ok=True)
    with open(f"static/metadata/{task_id}.json", "w") as f:
        json.dump(spatial_meta, f, indent=2)

def load_image_to_numpy(upload_file: UploadFile) -> np.ndarray:
    filename = (upload_file.filename or "unknown.jpg").lower()
    upload_file.file.seek(0)
    file_bytes = upload_file.file.read()
    
    if filename.endswith((".tif", ".tiff")):
        with MemoryFile(file_bytes) as memfile:
            with memfile.open() as src:
                return np.transpose(src.read(), (1, 2, 0))
    else:
        arr = np.array(Image.open(io.BytesIO(file_bytes)).convert("RGB"))
        return np.concatenate([arr, np.zeros((arr.shape[0], arr.shape[1], 1), dtype=arr.dtype)], axis=-1)

def prep_for_pil(arr: np.ndarray, band_order: str = "RGBN") -> np.ndarray:
    """Safely extracts true RGB channels for visualization regardless of input format."""
    if band_order == "BGRN":
        rgb_arr = arr[..., [2, 1, 0]]  # Swap Blue and Red
    elif band_order == "NRGB":
        rgb_arr = arr[..., [1, 2, 3]]  # Drop NIR, take RGB
    else:
        rgb_arr = arr[..., :3]         # Default RGB
        
    if arr.dtype != np.uint8:
        arr_f32 = rgb_arr.astype(np.float32)
        v_max = np.percentile(arr_f32, 98) or (arr_f32.max() if arr_f32.max() > 0 else 1.0)
        return (np.power(np.clip(arr_f32 / v_max, 0.0, 1.0), 1.0 / 1.2) * 255.0).astype(np.uint8)
    return rgb_arr

def create_multi_class_change_map(mask_t1: np.ndarray, mask_t2: np.ndarray) -> np.ndarray:
    h, w = mask_t1.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    
    f1, f2 = (mask_t1 == 1), (mask_t2 == 1)
    
    rgb[f1 & ~f2] = [239, 68, 68]
    rgb[~f1 & f2] = [34, 197, 94]
    rgb[f1 & f2]  = [255, 255, 255]
    
    water_stable = (mask_t1 == 4) & (mask_t2 == 4)
    snow_stable = (mask_t1 == 2) & (mask_t2 == 2)
    cloud_present = (mask_t1 == 3) | (mask_t2 == 3)
    
    rgb[water_stable] = [59, 130, 246]
    rgb[snow_stable] = [34, 211, 238]
    rgb[cloud_present] = [249, 115, 22]
    
    return rgb

# ── Endpoints ─────────────────────────────────────────────────────────────────

@router.post("/detect-change", response_model=ChangeDetectionResponse)
async def detect_change(
    image_t1: UploadFile = File(...),
    image_t2: UploadFile = File(...),
    model_name: str = Form("attention_unet"),
    threshold: float = Form(0.5),
    contrast_stretch: bool = Form(True),
    percentile_2_98: bool = Form(True),
    esa_offset_fix: bool = Form(False),
    enable_ndvi_veto: bool = Form(True),
    ndvi_threshold: float = Form(0.25),
    detect_snow_clouds: bool = Form(False),
    band_order: str = Form("RGBN")
):
    task_id = uuid.uuid4().hex[:12]
    validate_image_dimensions_safe(image_t1, image_t2, task_id)
    arr_t1, arr_t2 = load_image_to_numpy(image_t1), load_image_to_numpy(image_t2)

    inf_kwargs = {
        "contrast_stretch": contrast_stretch, "percentile_2_98": percentile_2_98,
        "esa_offset_fix": esa_offset_fix, "enable_ndvi_veto": enable_ndvi_veto,
        "ndvi_threshold": ndvi_threshold, "detect_snow_clouds": detect_snow_clouds,
        "band_order": band_order
    }
    return run_pipeline(task_id, arr_t1, arr_t2, InferenceService(model_name=model_name, threshold=threshold), inf_kwargs)

@router.post("/detect-forest-snow", response_model=ChangeDetectionResponse)
async def detect_forest_snow(
    image_t1: UploadFile = File(...),
    image_t2: UploadFile = File(...),
    model_name: str = Form("attention_unet"),
    threshold: float = Form(0.5),
    contrast_stretch: bool = Form(True),
    percentile_2_98: bool = Form(True),
    esa_offset_fix: bool = Form(False),
    enable_ndvi_veto: bool = Form(True),
    ndvi_threshold: float = Form(0.25),
    detect_snow_clouds: bool = Form(True),
    band_order: str = Form("RGBN")
):
    task_id = uuid.uuid4().hex[:12]
    validate_image_dimensions_safe(image_t1, image_t2, task_id)
    arr_t1, arr_t2 = load_image_to_numpy(image_t1), load_image_to_numpy(image_t2)

    inf_kwargs = {
        "contrast_stretch": contrast_stretch, "percentile_2_98": percentile_2_98,
        "esa_offset_fix": esa_offset_fix, "enable_ndvi_veto": enable_ndvi_veto,
        "ndvi_threshold": ndvi_threshold, "detect_snow_clouds": detect_snow_clouds,
        "band_order": band_order
    }
    return run_pipeline(task_id, arr_t1, arr_t2, InferenceService(model_name=model_name, threshold=threshold), inf_kwargs)

@router.post("/detect-change-automated", response_model=ChangeDetectionResponse)
async def detect_change_automated(query: STACQueryRequest):
    task_id = uuid.uuid4().hex[:12]
    try:
        # The new STACService guarantees these arrays are edge-to-edge perfect and identically sized
        arr_t1, mgrs_id, crs_identity, utm_bounds = _stac_service.fetch_tile_array(query.bbox, query.date_t1, query.max_cloud_cover)
        arr_t2, _, _, _ = _stac_service.fetch_tile_array(query.bbox, query.date_t2, query.max_cloud_cover, preferred_mgrs=mgrs_id)
        
        if (arr_t1.shape[0] * arr_t1.shape[1]) > MAX_PIXEL_LIMIT:
            raise HTTPException(status_code=413, detail="Selected area exceeds 50M pixel limit.")

        # Save metadata for the frontend
        os.makedirs("static/metadata", exist_ok=True)
        with open(f"static/metadata/{task_id}.json", "w") as f:
            json.dump({
                "crs_wkt": crs_identity, 
                "transform": list(rasterio.transform.from_bounds(*utm_bounds, arr_t1.shape[1], arr_t1.shape[0]))[:6], 
                "width": arr_t1.shape[1], 
                "height": arr_t1.shape[0]
            }, f, indent=2)

        # Build inference parameters, explicitly checking frontend flags
        inf_kwargs = {
            "contrast_stretch": getattr(query, 'contrast_stretch', True),
            "percentile_2_98": getattr(query, 'percentile_2_98', True),
            "esa_offset_fix": getattr(query, 'esa_offset_fix', False),
            "enable_ndvi_veto": getattr(query, 'enable_ndvi_veto', True),
            "ndvi_threshold": getattr(query, 'ndvi_threshold', 0.25),
            "detect_snow_clouds": getattr(query, 'detect_snow_clouds', False),
            "band_order": getattr(query, 'band_order', 'RGBN')
        }
        
        # Execute the Sliding Window Inference
        return run_pipeline(task_id, arr_t1, arr_t2, InferenceService(model_name=query.model_name, threshold=query.threshold), inf_kwargs)
        
    except HTTPException as http_exc:
        raise http_exc
    except Exception as e:
        logger.exception("Error during automated STAC change detection: %s", str(e))
        raise HTTPException(status_code=500, detail=str(e))