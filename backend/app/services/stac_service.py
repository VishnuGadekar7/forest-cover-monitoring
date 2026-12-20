"""
STAC Service
=============
Queries cloud-free Sentinel-2 Level-2A satellite imagery via AWS Element84 Earth Search API.
Streams visible (RGB), Near-Infrared (NIR), and Shortwave Infrared (SWIR) bands directly from S3.
Implements rigorous spatial footprint validation via Shapely to guarantee 100% AOI coverage.
Features a thread-safe, size-bounded LRU cache to prevent memory leaks in production.
"""

import numpy as np
import rasterio
from rasterio.windows import from_bounds
from rasterio.warp import transform_bounds
from pystac_client import Client
from shapely.geometry import box, shape
from PIL import Image as PILImage
import logging
from threading import Lock
from collections import OrderedDict

logger = logging.getLogger(__name__)

class STACService:
    def __init__(self, max_cache_size: int = 32):
        # AWS Element84 Earth Search API (No authentication required)
        self.catalog_url = "https://earth-search.aws.element84.com/v1"
        self.client = Client.open(self.catalog_url)
        self.collection = "sentinel-2-l2a"
        
        # Bounded LRU Cache configuration to prevent memory exhaustion
        self.max_cache_size = max_cache_size
        self._tile_cache = OrderedDict()
        self._cache_lock = Lock()

    def search_best_item(self, bbox: list[float], date_range: str, max_cloud_cover: int = 10, preferred_mgrs: str = None) -> any:
        """
        Find the best STAC item by ensuring 100% spatial overlap before evaluating cloud cover.
        """
        search = self.client.search(
            collections=[self.collection],
            bbox=bbox,
            datetime=date_range,
            query={"eo:cloud_cover": {"lt": max_cloud_cover}},
            max_items=100
        )
        items = list(search.items())
        
        if not items:
            return None

        if preferred_mgrs:
            matching = [it for it in items if it.properties.get("s2:mgrs_tile") == preferred_mgrs]
            if matching:
                items = matching

        aoi = box(*bbox)
        valid_items = []
        
        for item in items:
            if not item.geometry:
                continue
                
            footprint = shape(item.geometry)
            overlap = footprint.intersection(aoi).area / aoi.area
            
            if overlap > 0.999:
                valid_items.append(item)

        if not valid_items:
            logger.warning(f"Found {len(items)} items, but NONE provided 100% coverage of the bounding box.")
            return None

        valid_items.sort(key=lambda x: x.properties.get("eo:cloud_cover", 100))
        return valid_items[0]

    def fetch_tile_array(self, bbox: list[float], date_range: str, max_cloud_cover: int = 10, preferred_mgrs: str = None) -> tuple[np.ndarray, str, str, tuple[float, float, float, float]]:
        """
        Query the STAC catalog and stream up to 5 bands (R, G, B, NIR, SWIR) for the given bounding box.
        Maintains a size-bounded memory cache to safely optimize performance under load.
        """
        # Create a hashable cache key from parameters
        cache_key = (tuple(bbox), date_range, max_cloud_cover, preferred_mgrs)
        
        with self._cache_lock:
            if cache_key in self._tile_cache:
                logger.info(f"Cache hit for STAC query: {date_range}. Moving key to front.")
                # Move item to end to mark it as most recently used
                self._tile_cache.move_to_end(cache_key)
                cached_arr, mgrs_id, crs_string, transformed_bbox = self._tile_cache[cache_key]
                return cached_arr.copy(), mgrs_id, crs_string, transformed_bbox

        # Proceed with streaming if cache miss
        best_item = self.search_best_item(bbox, date_range, max_cloud_cover, preferred_mgrs)
        
        if not best_item:
            raise ValueError(f"No fully-covering Sentinel-2 tiles found for {date_range} under {max_cloud_cover}% clouds.")
        
        mgrs_id = best_item.properties.get("s2:mgrs_tile")
        logger.info(f"Using STAC Item: {best_item.id} (MGRS: {mgrs_id}) with {best_item.properties.get('eo:cloud_cover')}% clouds.")
        
        base_bands = ['red', 'green', 'blue', 'nir']
        optional_bands = ['swir16']
        
        for b in base_bands:
            if b not in best_item.assets:
                raise ValueError(f"Required band '{b}' is missing from STAC item {best_item.id}")

        active_bands = base_bands.copy()
        for ob in optional_bands:
            if ob in best_item.assets:
                active_bands.append(ob)

        band_arrays = []
        target_shape = None
        crs_string = None
        transformed_bbox = None
        
        logger.info(f"Streaming {active_bands} bands from AWS S3...")
        
        with rasterio.Env(AWS_NO_SIGN_REQUEST='YES'):
            sample_href = best_item.assets['red'].href
            try:
                with rasterio.open(sample_href) as sample_src:
                    src_crs = sample_src.crs

                    if src_crs.to_epsg():
                        crs_string = f"EPSG:{src_crs.to_epsg()}"
                    else:
                        crs_string = src_crs.to_wkt()
                    
                    transformed_bbox = transform_bounds('EPSG:4326', src_crs, *bbox)
                    window = from_bounds(*transformed_bbox, sample_src.transform).round_offsets().round_lengths()
                    
                    image_box = box(*sample_src.bounds)
                    query_box = box(*transformed_bbox)
                    if image_box.intersection(query_box).area / query_box.area < 0.999:
                        raise RuntimeError(f"Transformed bounds fall outside source bounds for item {best_item.id}")
                    
                    logger.info(f"STAC Item {best_item.id} - CRS: {crs_string}, BBox: {transformed_bbox}, Window: {window}") 

                    for band_name in active_bands:
                        href = best_item.assets[band_name].href
                        with rasterio.open(href) as src:
                            data = src.read(1, window=window)
                            
                            if target_shape is None:
                                target_shape = data.shape
                            elif data.shape != target_shape:
                                temp_img = PILImage.fromarray(data.astype(np.float32), mode="F")
                                temp_img = temp_img.resize((target_shape[1], target_shape[0]), PILImage.BILINEAR)
                                data = np.array(temp_img).astype(data.dtype)
                            
                            band_arrays.append(data)
            except Exception as e:
                logger.error(f"Failed to stream bands from STAC: {e}")
                raise RuntimeError(f"STAC Streaming Error: {e}")
        
        arr = np.stack(band_arrays, axis=0) 
        arr = np.transpose(arr, (1, 2, 0)) 
        
        # Write to cache with eviction enforcement
        with self._cache_lock:
            # If entry already existed while we were streaming, update it
            if cache_key in self._tile_cache:
                self._tile_cache.move_to_end(cache_key)
            self._tile_cache[cache_key] = (arr.copy(), mgrs_id, crs_string, transformed_bbox)
            
            # Evict oldest entry if size exceeds maximum allocation limit
            if len(self._tile_cache) > self.max_cache_size:
                oldest_key, _ = self._tile_cache.popitem(last=False)
                logger.info(f"Cache capacity reached. Evicted oldest STAC tile entry from memory.")
            
        return arr, mgrs_id, crs_string, transformed_bbox

    def clear_cache(self):
        """Manually clear out cached tiles to instantly free memory."""
        with self._cache_lock:
            self._tile_cache.clear()
            logger.info("STAC tile array cache cleared.")