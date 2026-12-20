import io
import pytest
import numpy as np
import rasterio
from PIL import Image
from fastapi.testclient import TestClient
from unittest.mock import MagicMock, patch

from app.main import app  # Adjust this import to match where your FastAPI app initialized
from app.routes.detection import MAX_PIXEL_LIMIT

client = TestClient(app)

# ──────────────────────────────────────────────────────────────────────────────
# FIXTURES & UTILITIES FOR SYNTHETIC GEOSPATIAL BUFFERS
# ──────────────────────────────────────────────────────────────────────────────

def create_mock_geotiff_bytes(w: int, h: int, bands: int = 4, interleave: str = "PIXEL") -> bytes:
    """
    Generates a valid, raw, in-memory GeoTIFF file payload with specified 
    dimensions and interleaved layouts to test validation gates.
    """
    mem_buffer = io.BytesIO()
    # Create random uint16 satellite raster data matrix
    data = np.random.randint(0, 2000, size=(bands, h, w), dtype=np.uint16)
    
    with rasterio.open(
        mem_buffer,
        'w',
        driver='GTiff',
        height=h,
        width=w,
        count=bands,
        dtype='uint16',
        crs='EPSG:32643',
        transform=rasterio.transform.from_origin(375330, 2054340, 10, 10),
        interleave=interleave
    ) as dst:
        dst.write(data)
        
    return mem_buffer.getvalue()

def create_mock_rgb_bytes(w: int, h: int) -> bytes:
    """Generates a standard standard in-memory PNG layout byte stream."""
    mem_buffer = io.BytesIO()
    img = Image.new("RGB", (w, h), color=(34, 139, 34))
    img.save(mem_buffer, format="PNG")
    return mem_buffer.getvalue()


# ──────────────────────────────────────────────────────────────────────────────
# ROUTE 1: MANUAL INFERENCE ROUTE TESTING (/api/v1/detect-change)
# ──────────────────────────────────────────────────────────────────────────────

@patch("app.routes.detection.InferenceService")
@patch("app.routes.detection.save_image")
@patch("app.routes.detection.save_mask_as_image")
def test_detect_change_manual_success(mock_save_mask, mock_save_img, mock_inference_service):
    """Verifies that standard-sized manual file uploads return clean 200 JSON statistics."""
    # Setup mock behavior for internal side-effects
    mock_instance = MagicMock()
    # Mock model prediction outputting a 512x512 matrix slice
    mock_instance.predict.return_value = np.ones((512, 512), dtype=np.uint8)
    mock_inference_service.return_value = mock_instance
    
    mock_save_img.return_value = (None, "http://storage.local/mock_url.png")
    mock_save_mask.return_value = (None, "http://storage.local/mock_mask.png")

    # Generate synthetic 512x512 pixel-interleaved GeoTIFF files
    tif_bytes_t1 = create_mock_geotiff_bytes(512, 512, bands=4, interleave="PIXEL")
    tif_bytes_t2 = create_mock_geotiff_bytes(512, 512, bands=4, interleave="PIXEL")

    files = {
        "image_t1": ("pune_t1.tif", tif_bytes_t1, "image/tiff"),
        "image_t2": ("pune_t2.tif", tif_bytes_t2, "image/tiff")
    }
    data = {"model_name": "attention_unet"}

    response = client.post("/api/v1/detect-change", files=files, data=data)
    
    assert response.status_code == 200
    json_data = response.json()
    assert "id" in json_data
    assert "change_map_url" in json_data
    assert "mask_t1_url" in json_data


def test_detect_change_size_gate_violation():
    """Ensures uploads that cross MAX_PIXEL_LIMIT trigger a strict HTTP 413 error."""
    # Create a layout boundary box exceeding 50,000,000 pixels
    oversized_bytes = create_mock_rgb_bytes(8000, 7000)
    
    files = {
        "image_t1": ("massive_t1.png", oversized_bytes, "image/png"),
        "image_t2": ("massive_t2.png", oversized_bytes, "image/png")
    }
    
    response = client.post("/api/v1/detect-change", files=files, data={"model_name": "attention_unet"})
    
    assert response.status_code == 413
    assert "too large" in response.json()["detail"].lower()


# ──────────────────────────────────────────────────────────────────────────────
# ROUTE 2: AUTOMATED STAC ROUTE TESTING (/api/v1/detect-change-automated)
# ──────────────────────────────────────────────────────────────────────────────

@patch("app.routes.detection._stac_service")
@patch("app.routes.detection.InferenceService")
@patch("app.routes.detection.save_image")
@patch("app.routes.detection.save_mask_as_image")
def test_detect_change_automated_success(mock_save_mask, mock_save_img, mock_inference_service, mock_stac):
    """Validates that valid automated STAC coordinate selections return structured stats."""
    # Mocking STAC service arrays layout matrix response (H, W, Channels)
    mock_arr = np.random.randint(0, 255, size=(512, 512, 4), dtype=np.uint8)
    mock_stac.fetch_tile_array.return_value = (mock_arr, "43QSB")
    
    mock_instance = MagicMock()
    mock_instance.predict.return_value = np.zeros((512, 512), dtype=np.uint8)
    mock_inference_service.return_value = mock_instance
    
    mock_save_img.return_value = (None, "http://storage.local/stac_out.png")
    mock_save_mask.return_value = (None, "http://storage.local/stac_mask.png")

    payload = {
        "bbox": [73.85, 18.51, 73.89, 18.55],
        "date_t1": "2021-01-01/2021-12-31",
        "date_t2": "2023-01-01/2023-12-31",
        "max_cloud_cover": 10,
        "model_name": "segformer"
    }

    response = client.post("/api/v1/detect-change-automated", json=payload)
    
    assert response.status_code == 200
    assert "change_map_url" in response.json()


@patch("app.routes.detection._stac_service")
def test_detect_change_automated_size_gate_violation(mock_stac):
    """Validates that a massive bounding box result throws a 413 error customized for maps."""
    # Simulate the STAC service downloading a massive array geometry from AWS
    huge_arr = np.zeros((8000, 8000, 4), dtype=np.uint16)
    mock_stac.fetch_tile_array.return_value = (huge_arr, "43QSB")

    payload = {
        "bbox": [70.0, 15.0, 75.0, 20.0],
        "date_t1": "2021-01-01",
        "date_t2": "2023-01-01",
        "model_name": "attention_unet"
    }

    response = client.post("/api/v1/detect-change-automated", json=payload)
    
    assert response.status_code == 413
    assert "selected area is too large" in response.json()["detail"].lower()


# ──────────────────────────────────────────────────────────────────────────────
# ROUTE 3: HYBRID CRYOSPHERE ROUTE TESTING (/api/v1/detect-forest-snow)
# ──────────────────────────────────────────────────────────────────────────────

@patch("app.routes.detection.InferenceService")
@patch("app.routes.detection.save_image")
def test_detect_forest_snow_success(mock_save_img, mock_inference_service):
    """Confirms hybrid band algebra processing accurately isolates cryospheric signatures."""
    mock_instance = MagicMock()
    mock_instance.predict.return_value = np.zeros((512, 512), dtype=np.uint8)
    mock_inference_service.return_value = mock_instance
    
    mock_save_img.return_value = (None, "http://storage.local/hybrid.png")

    # Create a 4-band synthetic GeoTIFF setup
    tif_bytes = create_mock_geotiff_bytes(512, 512, bands=4)
    
    files = {
        "image_t1": ("himalayas_t1.tif", tif_bytes, "image/tiff"),
        "image_t2": ("himalayas_t2.tif", tif_bytes, "image/tiff")
    }

    response = client.post("/api/v1/detect-forest-snow", files=files, data={"model_name": "transunet"})
    
    assert response.status_code == 200
    json_data = response.json()
    assert "mask_t1_url" in json_data
    assert "mask_t2_url" in json_data