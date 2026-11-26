"""
Inference Service
==================
Wraps the loaded model and exposes a single predict() method that
accepts a PIL Image and returns a binary or categorical numpy mask.

Design:
  - Stateless: no instance variables mutate after construction.
  - GPU-safe: tensors moved to the correct device before forward pass.
  - Batch-safe: processes one image at a time (extend to batch if needed).
  - torch.no_grad() context prevents gradient computation overhead.
"""

import numpy as np
import torch
from PIL import Image
import tensorflow as tf
import torch.nn.functional as F
from typing import Union

from app.services.model_loader import ModelLoader

class InferenceService:
    """Runs semantic segmentation inference using one of the available models."""

    def __init__(self, model_name: str = "attention_unet", threshold: float = 0.5):
        self.threshold = threshold
        loader = ModelLoader.get_model(model_name)
        self.model = loader.model
        self.device = loader.device
        self.is_keras = getattr(loader, "is_keras", False)
        self.expected_in_ch = getattr(loader, "expected_in_ch", 4)
        
        if self.is_keras:
            # Pre-compile the graph with XLA once during startup
            self._compiled_predict = tf.function(
                self.model, 
                jit_compile=True, 
                reduce_retracing=True
            )

    def predict(self, image_data: Union[Image.Image, np.ndarray], **kwargs) -> np.ndarray:
        if isinstance(image_data, Image.Image):
            image_data = np.array(image_data)
        if self.is_keras:
            return self._predict_keras(image_data, **kwargs)
        return self._predict_pytorch(image_data, **kwargs)

    def colorize_mask(self, mask_array: np.ndarray) -> np.ndarray:
        """
        Converts a categorical mask (0..4) into an RGB image array.
        
        Color Schema (RGB):
        -------------------
        0: Bare Ground → [0, 0, 0]       (black)
        1: Forest      → [34, 197, 94]   (green-500)
        2: Snow & Ice  → [34, 211, 238]  (cyan-400)
        3: Clouds      → [249, 115, 22]  (orange-500)
        4: Water       → [59, 130, 246]  (blue-500)
        """
        h, w = mask_array.shape
        color_mask = np.zeros((h, w, 3), dtype=np.uint8)
        
        color_mask[mask_array == 1] = [34, 197, 94]   # Forest (green-500)
        color_mask[mask_array == 2] = [34, 211, 238]  # Snow & Ice (cyan-400)
        color_mask[mask_array == 3] = [249, 115, 22]  # Clouds (orange-500)
        color_mask[mask_array == 4] = [59, 130, 246]  # Water (blue-500)
        
        return color_mask

    def _predict_keras(
        self,
        arr: np.ndarray,
        contrast_stretch: bool = False,
        percentile_2_98: bool = False,
        esa_offset_fix: bool = False,
        enable_ndvi_veto: bool = True,
        ndvi_threshold: float = 0.25,
        detect_snow_clouds: bool = False,
        band_order: str = "RGBN",
        region_profile: str = "india"
    ) -> np.ndarray:
        arr = arr.astype(np.float32)
        if arr.ndim != 3:
            raise ValueError(f"Expected a 3D spectral matrix stack, but received shape: {arr.shape}")
        
        if arr.shape[0] < arr.shape[1] and arr.shape[0] < arr.shape[2]:
            arr = np.transpose(arr, (1, 2, 0))

        original_h, original_w = arr.shape[:2]
        is_padded = original_h < 512 or original_w < 512
        num_channels = arr.shape[-1]

        tensor = tf.convert_to_tensor(arr, dtype=tf.float32)
        if original_h != 512 or original_w != 512:
            tensor = tf.image.resize(tensor, [512, 512], method='bilinear')

        raw_max = tf.reduce_max(tensor).numpy()
        
        # ════════════════════════════════════════════════════════════════
        # STEP 1: NORMALIZE TO REFLECTANCE
        # ════════════════════════════════════════════════════════════════
        if raw_max <= 2.0:
            tensor_reflectance = tensor
        elif raw_max <= 255.0:
            tensor_reflectance = tensor / 255.0
        else:
            tensor_reflectance = tf.clip_by_value(tensor, 0.0, 10000.0) / 10000.0
            if esa_offset_fix:
                tensor_reflectance = tf.clip_by_value(tensor_reflectance - 0.1, 0.0, 1.0)
        
        # ════════════════════════════════════════════════════════════════
        # STEP 2: APPLY CONTRAST STRETCH FOR MODEL INPUT ONLY
        # ════════════════════════════════════════════════════════════════
        if contrast_stretch and percentile_2_98:
            channels = []
            for c in range(num_channels):
                channel_data = tensor_reflectance[..., c]
                flat_channel = tf.reshape(channel_data, [-1])
                total_pixels = tf.cast(tf.shape(flat_channel)[0], tf.float32)
                sorted_ch = tf.sort(flat_channel, direction='ASCENDING')
                p2_idx = tf.cast(tf.math.round(total_pixels * 0.02), tf.int32)
                p98_idx = tf.cast(tf.math.round(total_pixels * 0.98), tf.int32)
                p2 = sorted_ch[p2_idx]
                p98 = sorted_ch[p98_idx]
                stretched = tf.clip_by_value((channel_data - p2) / (p98 - p2 + 1e-8), 0.0, 1.0)
                channels.append(tf.expand_dims(stretched, axis=-1))
            tensor_for_model = tf.concat(channels, axis=-1)
        else:
            tensor_for_model = tensor_reflectance

        # ════════════════════════════════════════════════════════════════
        # STEP 3: EXTRACT BANDS (USE REFLECTANCE FOR SPECTRAL INDICES)
        # ════════════════════════════════════════════════════════════════
        if raw_max <= 255.0 and raw_max > 2.0:
            red_b, green_b, blue_b = tensor_reflectance[..., 0:1], tensor_reflectance[..., 1:2], tensor_reflectance[..., 2:3]
            exg = (2.0 * green_b) - red_b - (blue_b * 2.0)
            nir_b = tf.clip_by_value(green_b + exg, 0.0, 1.0)
            swir_b = None
        else:
            swir_b = tensor_reflectance[..., 4:5] if num_channels >= 5 else None
            if band_order == "RGBN":
                red_b, green_b, blue_b, nir_b = tensor_reflectance[..., 0:1], tensor_reflectance[..., 1:2], tensor_reflectance[..., 2:3], tensor_reflectance[..., 3:4]
            elif band_order == "NRGB":
                nir_b, red_b, green_b, blue_b = tensor_reflectance[..., 0:1], tensor_reflectance[..., 1:2], tensor_reflectance[..., 2:3], tensor_reflectance[..., 3:4]
            else:
                blue_b, green_b, red_b, nir_b = tensor_reflectance[..., 0:1], tensor_reflectance[..., 1:2], tensor_reflectance[..., 2:3], tensor_reflectance[..., 3:4]

        # ════════════════════════════════════════════════════════════════
        # STEP 4: MODEL INFERENCE (USE CONTRAST-STRETCHED DATA)
        # ════════════════════════════════════════════════════════════════
        if raw_max <= 255.0 and raw_max > 2.0:
            red_m, green_m, blue_m = tensor_for_model[..., 0:1], tensor_for_model[..., 1:2], tensor_for_model[..., 2:3]
            exg_m = (2.0 * green_m) - red_m - (blue_m * 2.0)
            nir_m = tf.clip_by_value(green_m + exg_m, 0.0, 1.0)
            model_input = tf.concat([red_m, green_m, blue_m, nir_m], axis=-1)
        else:
            if band_order == "RGBN":
                model_input = tf.concat([
                    tensor_for_model[..., 0:1],  # R
                    tensor_for_model[..., 1:2],  # G
                    tensor_for_model[..., 2:3],  # B
                    tensor_for_model[..., 3:4]   # N
                ], axis=-1)
            elif band_order == "NRGB":
                model_input = tf.concat([
                    tensor_for_model[..., 1:2],  # R
                    tensor_for_model[..., 2:3],  # G
                    tensor_for_model[..., 3:4],  # B
                    tensor_for_model[..., 0:1]   # N
                ], axis=-1)
            else:
                model_input = tf.concat([
                    tensor_for_model[..., 2:3],  # R
                    tensor_for_model[..., 1:2],  # G
                    tensor_for_model[..., 0:1],  # B
                    tensor_for_model[..., 3:4]   # N
                ], axis=-1)
        
        input_tensor = tf.expand_dims(model_input, axis=0)
        probs = self._compiled_predict(input_tensor, training=False)
        mask_512 = tf.cast(probs > self.threshold, tf.float32)

        # NDVI veto (use reflectance values)
        if enable_ndvi_veto:
            ndvi = (nir_b - red_b) / (nir_b + red_b + 1e-8)
            mask_512 = tf.where(
                tf.logical_and(mask_512 == 1.0, tf.expand_dims(ndvi, axis=0) < ndvi_threshold),
                tf.zeros_like(mask_512),
                mask_512
            )
            
        # ════════════════════════════════════════════════════════════════
        # STEP 5: MULTI-CLASS DETECTION (USE REFLECTANCE VALUES)
        # ════════════════════════════════════════════════════════════════
        if detect_snow_clouds:
            # ═══════════════════════════════════════════════════════════
            # PRE-COMPUTE SPECTRAL INDICES
            # ═══════════════════════════════════════════════════════════
            brightness = (red_b + green_b + blue_b) / 3.0
            ndwi = (green_b - nir_b) / (green_b + nir_b + 1e-8)
            
            if swir_b is not None:
                mndwi = (green_b - swir_b) / (green_b + swir_b + 1e-8)
                ndsi = (green_b - swir_b) / (green_b + swir_b + 1e-8)
            else:
                mndwi = ndwi
                ndsi = None
            
            # ═══════════════════════════════════════════════════════════
            # 1. BULLETPROOF WATER DETECTION
            # Physics: Water absorbs light + absorbs NIR + NOT RED DOMINANT
            # ═══════════════════════════════════════════════════════════
            # THE FIX: Spectral Shape Rejector (Dirt/Rock is Red-dominant)
            is_water_color = tf.logical_or(green_b > red_b, blue_b > red_b)
            
            if region_profile == "india":
                is_wet_ndwi = ndwi > 0.15
                is_wet_mndwi = (mndwi > 0.25) if swir_b is not None else tf.constant(False)
                is_wet = tf.logical_or(is_wet_ndwi, is_wet_mndwi)
                
                is_dark = brightness < 0.30
                absorbs_nir = nir_b < 0.20
                
                water_candidate = tf.logical_and(tf.logical_and(is_wet, is_dark), absorbs_nir)
                water_mask = tf.logical_and(water_candidate, is_water_color)
            else:
                water_candidate = tf.logical_and(
                    tf.logical_and(ndwi > 0.25, nir_b < 0.15),
                    brightness < 0.35
                )
                water_mask = tf.logical_and(water_candidate, is_water_color)
            
            # ═══════════════════════════════════════════════════════════
            # 2. BULLETPROOF SNOW DETECTION
            # ═══════════════════════════════════════════════════════════
            if swir_b is not None:
                if region_profile == "india":
                    is_snowy_index = ndsi > 0.30
                    is_bright_enough = brightness > 0.40
                    reflects_nir = nir_b > 0.20
                    
                    snow_candidate = tf.logical_and(
                        tf.logical_and(is_snowy_index, is_bright_enough),
                        reflects_nir
                    )
                    snow_mask = tf.logical_and(snow_candidate, tf.logical_not(water_mask))
                else:
                    snow_mask = tf.logical_and(
                        tf.logical_and(ndsi > 0.40, brightness > 0.50),
                        nir_b > 0.25
                    )
            else:
                nir_red_ratio = nir_b / (red_b + 1e-8)
                snow_candidate = tf.logical_and(
                    tf.logical_and(nir_red_ratio > 0.85, brightness > 0.45),
                    ndwi < 0.10
                )
                snow_mask = tf.logical_and(snow_candidate, tf.logical_not(water_mask))
            
            # ═══════════════════════════════════════════════════════════
            # 3. BULLETPROOF CLOUD DETECTION
            # ═══════════════════════════════════════════════════════════
            max_rgb = tf.maximum(tf.maximum(red_b, green_b), blue_b)
            min_rgb = tf.minimum(tf.minimum(red_b, green_b), blue_b)
            rgb_uniformity = max_rgb - min_rgb
            
            if region_profile == "india":
                is_thick_cloud = tf.logical_and(brightness > 0.45, rgb_uniformity < 0.08)
                is_thin_cloud = tf.logical_and(
                    tf.logical_and(brightness > 0.35, rgb_uniformity < 0.04),
                    nir_b > 0.40
                )
                
                cloud_candidate = tf.logical_or(is_thick_cloud, is_thin_cloud)
                cloud_mask = tf.logical_and(
                    cloud_candidate,
                    tf.logical_and(
                        tf.logical_not(snow_mask),
                        tf.logical_not(water_mask)
                    )
                )
            else:
                cloud_candidate = tf.logical_and(brightness > 0.50, rgb_uniformity < 0.08)
                cloud_mask = tf.logical_and(
                    cloud_candidate,
                    tf.logical_and(tf.logical_not(snow_mask), tf.logical_not(water_mask))
                )
            
            # ═══════════════════════════════════════════════════════════
            # CLASS HIERARCHY APPLICATION
            # ═══════════════════════════════════════════════════════════
            final_mask = tf.where(mask_512 == 1.0, 1.0, tf.zeros_like(mask_512))
            final_mask = tf.where(tf.expand_dims(water_mask, axis=0), 4.0, final_mask)
            final_mask = tf.where(tf.expand_dims(snow_mask, axis=0), 2.0, final_mask)
            final_mask = tf.where(tf.expand_dims(cloud_mask, axis=0), 3.0, final_mask)
        else:
            final_mask = mask_512
        
        # Resize back
        if is_padded:
            mask_np = tf.squeeze(final_mask[0, :original_h, :original_w, :]).numpy().astype(np.uint8)
        else:
            if original_h != 512 or original_w != 512:
                final_mask = tf.image.resize(final_mask, [original_h, original_w], method='nearest')
            mask_np = tf.squeeze(final_mask).numpy().astype(np.uint8)
        
        return mask_np

    @torch.no_grad()
    def _predict_pytorch(
        self,
        image_array: np.ndarray,
        contrast_stretch: bool = False,
        percentile_2_98: bool = False,
        esa_offset_fix: bool = False,
        enable_ndvi_veto: bool = True,
        ndvi_threshold: float = 0.25,
        detect_snow_clouds: bool = False,
        band_order: str = "RGBN",
        region_profile: str = "india"
    ) -> np.ndarray:
        image_array = image_array.astype(np.float32)
        if image_array.ndim != 3:
            raise ValueError(f"Expected a 3D spectral matrix stack, but received shape: {image_array.shape}")

        if image_array.shape[0] < image_array.shape[1] and image_array.shape[0] < image_array.shape[2]:
            image_array = np.transpose(image_array, (1, 2, 0))

        original_h, original_w = image_array.shape[:2]
        is_padded = original_h < 512 or original_w < 512

        tensor = torch.from_numpy(image_array).permute(2, 0, 1).unsqueeze(0)
        if original_h != 512 or original_w != 512:
            tensor = F.interpolate(tensor, size=(512, 512), mode='bilinear', align_corners=False)

        raw_max = tensor.max().item()
        
        # ════════════════════════════════════════════════════════════════
        # STEP 1: NORMALIZE TO REFLECTANCE (0-1 RANGE)
        # ════════════════════════════════════════════════════════════════
        if raw_max <= 2.0:
            tensor_reflectance = tensor.clone()
        elif raw_max <= 255.0:
            tensor_reflectance = tensor / 255.0
        else:
            tensor_reflectance = torch.clamp(tensor, min=0.0, max=10000.0) / 10000.0
            if esa_offset_fix:
                tensor_reflectance = torch.clamp(tensor_reflectance - 0.1, min=0.0, max=1.0)
        
        # ════════════════════════════════════════════════════════════════
        # STEP 2: APPLY CONTRAST STRETCH FOR MODEL INPUT ONLY
        # ════════════════════════════════════════════════════════════════
        if contrast_stretch and percentile_2_98:
            tensor_for_model = tensor_reflectance.clone()
            for c in range(tensor_for_model.shape[1]):
                ch = tensor_for_model[:, c, :, :]
                p2 = torch.quantile(ch.flatten(), 0.02)
                p98 = torch.quantile(ch.flatten(), 0.98)
                if p98 - p2 > 1e-5:
                    tensor_for_model[:, c, :, :] = torch.clamp((ch - p2) / (p98 - p2), 0.0, 1.0)
        else:
            tensor_for_model = tensor_reflectance

        tensor_for_model = tensor_for_model.to(self.device)
        tensor_reflectance = tensor_reflectance.to(self.device)
        num_channels = tensor_reflectance.shape[1]

        # ════════════════════════════════════════════════════════════════
        # STEP 3: EXTRACT BANDS (USE REFLECTANCE FOR SPECTRAL INDICES)
        # ════════════════════════════════════════════════════════════════
        if raw_max <= 255.0 and raw_max > 2.0:
            red, green, blue = tensor_reflectance[:, 0:1, :, :], tensor_reflectance[:, 1:2, :, :], tensor_reflectance[:, 2:3, :, :]
            exg = (2.0 * green) - red - (blue * 2.0)
            nir = torch.clamp(green + exg, min=0.0, max=1.0)
            swir = None
        else:
            swir = tensor_reflectance[:, 4:5, :, :] if num_channels >= 5 else None
            if band_order == "RGBN":     
                red, green, blue, nir = tensor_reflectance[:, 0:1, :, :], tensor_reflectance[:, 1:2, :, :], tensor_reflectance[:, 2:3, :, :], tensor_reflectance[:, 3:4, :, :]
            elif band_order == "NRGB":   
                nir, red, green, blue = tensor_reflectance[:, 0:1, :, :], tensor_reflectance[:, 1:2, :, :], tensor_reflectance[:, 2:3, :, :], tensor_reflectance[:, 3:4, :, :]
            else:  # BGRN
                blue, green, red, nir = tensor_reflectance[:, 0:1, :, :], tensor_reflectance[:, 1:2, :, :], tensor_reflectance[:, 2:3, :, :], tensor_reflectance[:, 3:4, :, :]
        
        # ════════════════════════════════════════════════════════════════
        # STEP 4: MODEL INFERENCE (USE CONTRAST-STRETCHED DATA)
        # ════════════════════════════════════════════════════════════════
        if raw_max <= 255.0 and raw_max > 2.0:
            red_model, green_model, blue_model = tensor_for_model[:, 0:1, :, :], tensor_for_model[:, 1:2, :, :], tensor_for_model[:, 2:3, :, :]
            exg_model = (2.0 * green_model) - red_model - (blue_model * 2.0)
            nir_model = torch.clamp(green_model + exg_model, min=0.0, max=1.0)
            model_input = torch.cat([red_model, green_model, blue_model, nir_model], dim=1)
        else:
            if band_order == "RGBN":
                model_input = torch.cat([
                    tensor_for_model[:, 0:1, :, :],  # R
                    tensor_for_model[:, 1:2, :, :],  # G
                    tensor_for_model[:, 2:3, :, :],  # B
                    tensor_for_model[:, 3:4, :, :]   # N
                ], dim=1)
            elif band_order == "NRGB":
                model_input = torch.cat([
                    tensor_for_model[:, 1:2, :, :],  # R
                    tensor_for_model[:, 2:3, :, :],  # G
                    tensor_for_model[:, 3:4, :, :],  # B
                    tensor_for_model[:, 0:1, :, :]   # N
                ], dim=1)
            else:  # BGRN
                model_input = torch.cat([
                    tensor_for_model[:, 2:3, :, :],  # R
                    tensor_for_model[:, 1:2, :, :],  # G
                    tensor_for_model[:, 0:1, :, :],  # B
                    tensor_for_model[:, 3:4, :, :]   # N
                ], dim=1)
        
        # If model expects 5 channels, append NDVI as the 5th channel
        # to match training: img = [R, G, B, NIR], ndvi = (NIR-R)/(NIR+R) normalized to [0,1]
        if getattr(self, "expected_in_ch", None) == 5:
            ndvi_input = (nir - red) / (nir + red + 1e-6)
            ndvi_input = (ndvi_input + 1) / 2
            model_input = torch.cat([model_input, ndvi_input], dim=1)

        probs = torch.sigmoid(self.model(model_input))
        if enable_ndvi_veto:
            ndvi = (nir - red) / (nir + red + 1e-8)
            probs = torch.where(ndvi < ndvi_threshold, torch.zeros_like(probs), probs)

        final_mask = torch.zeros_like(probs)
        final_mask[probs > self.threshold] = 1.0

        # ════════════════════════════════════════════════════════════════
        # STEP 5: MULTI-CLASS DETECTION (USE REFLECTANCE VALUES)
        # ════════════════════════════════════════════════════════════════
        if detect_snow_clouds:
            # ═══════════════════════════════════════════════════════════
            # PRE-COMPUTE SPECTRAL INDICES
            # ═══════════════════════════════════════════════════════════
            brightness = (red + green + blue) / 3.0
            ndwi = (green - nir) / (green + nir + 1e-8)
            
            if swir is not None:
                mndwi = (green - swir) / (green + swir + 1e-8)
                ndsi = (green - swir) / (green + swir + 1e-8)
            else:
                mndwi = ndwi
                ndsi = None
            
            # ═══════════════════════════════════════════════════════════
            # 1. BULLETPROOF WATER DETECTION
            # Physics: Water absorbs light + absorbs NIR + NOT RED DOMINANT
            # ═══════════════════════════════════════════════════════════
            # THE FIX: Spectral Shape Rejector (Dirt/Rock is Red-dominant)
            is_water_color = (green > red) | (blue > red)
            
            if region_profile == "india":
                # Turbid Indian rivers need lower NDWI threshold
                is_wet_ndwi = ndwi > 0.15
                is_wet_mndwi = mndwi > 0.25 if swir is not None else torch.zeros_like(ndwi, dtype=torch.bool)
                is_wet = is_wet_ndwi | is_wet_mndwi
                
                is_dark = brightness < 0.30
                absorbs_nir = nir < 0.20
                
                # All conditions MUST be true (including color profile)
                water_mask = is_wet & is_dark & absorbs_nir & is_water_color
            else:
                # Standard global water detection
                water_mask = (ndwi > 0.25) & (nir < 0.15) & (brightness < 0.35) & is_water_color
            
            # ═══════════════════════════════════════════════════════════
            # 2. BULLETPROOF SNOW DETECTION
            # ═══════════════════════════════════════════════════════════
            if swir is not None:
                if region_profile == "india":
                    is_snowy_index = ndsi > 0.30
                    is_bright_enough = brightness > 0.40
                    reflects_nir = nir > 0.20
                    
                    snow_candidate = is_snowy_index & is_bright_enough & reflects_nir
                    snow_mask = snow_candidate & ~water_mask
                else:
                    snow_mask = (ndsi > 0.40) & (brightness > 0.50) & (nir > 0.25)
            else:
                nir_red_ratio = nir / (red + 1e-8)
                snow_candidate = (nir_red_ratio > 0.85) & (brightness > 0.45) & (ndwi < 0.10)
                snow_mask = snow_candidate & ~water_mask
            
            # ═══════════════════════════════════════════════════════════
            # 3. BULLETPROOF CLOUD DETECTION
            # ═══════════════════════════════════════════════════════════
            max_rgb = torch.max(torch.max(red, green), blue)
            min_rgb = torch.min(torch.min(red, green), blue)
            rgb_uniformity = max_rgb - min_rgb
            
            if region_profile == "india":
                is_thick_cloud = (brightness > 0.45) & (rgb_uniformity < 0.08)
                is_thin_cloud = (brightness > 0.35) & (rgb_uniformity < 0.04) & (nir > 0.40)
                
                cloud_candidate = is_thick_cloud | is_thin_cloud
                cloud_mask = cloud_candidate & ~snow_mask & ~water_mask
            else:
                cloud_candidate = (brightness > 0.50) & (rgb_uniformity < 0.08)
                cloud_mask = cloud_candidate & ~snow_mask & ~water_mask
            
            # ═══════════════════════════════════════════════════════════
            # CLASS HIERARCHY APPLICATION
            # ═══════════════════════════════════════════════════════════
            final_mask = torch.where(water_mask, torch.full_like(final_mask, 4.0), final_mask)
            final_mask = torch.where(snow_mask, torch.full_like(final_mask, 2.0), final_mask)
            final_mask = torch.where(cloud_mask, torch.full_like(final_mask, 3.0), final_mask)

        # Resize back to original dimensions
        if is_padded:
            mask_np = final_mask[:, :, :original_h, :original_w].squeeze().cpu().numpy().astype(np.uint8)
        else:
            if original_h != 512 or original_w != 512:
                final_mask = F.interpolate(final_mask, size=(original_h, original_w), mode='nearest')
            mask_np = final_mask.squeeze().cpu().numpy().astype(np.uint8)
        
        return mask_np