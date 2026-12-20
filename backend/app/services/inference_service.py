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

        # ── Colab-parity preprocessing (model_testing_4.ipynb prep_tile) ──
        # (H, W, C) reflectance*10000 -> (C, H, W) -> clip/1.5 + NDVI -> (5, H, W)
        arr_chw = np.transpose(image_array, (2, 0, 1))
        if arr_chw.shape[0] == 3:
            # 3-band upload (no NIR): pad a zero NIR band so NDVI can be computed.
            arr_chw = np.concatenate([arr_chw, np.zeros((1, *arr_chw.shape[1:]), dtype=arr_chw.dtype)], axis=0)
        if arr_chw.shape[0] < 4:
            raise ValueError(f"Expected at least 4 bands (R,G,B,NIR), got {arr_chw.shape[0]}")
        img = np.clip(arr_chw[:4].astype(np.float32) / 10000.0, 0.0, 1.5) / 1.5  # (4,H,W) in [0,1]
        red_np, nir_np = img[0], img[3]
        ndvi_np = (nir_np - red_np) / (nir_np + red_np + 1e-6)
        ndvi_np = (ndvi_np + 1.0) / 2.0
        colab5 = np.concatenate([img, ndvi_np[None]], axis=0).astype(np.float32)  # (5,H,W)

        # Select channels to match the model's trained input width.
        expected = self.expected_in_ch
        if expected == 5:
            model_input_np = colab5  # unetpp_attn: R,G,B,NIR,NDVI
        else:
            model_input_np = colab5[:4]  # all other models: R,G,B,NIR

        device = self.device
        model = self.model
        model.eval()

        def _starts(n: int, win: int, stride: int) -> list:
            if n <= win:
                return [0]
            s = list(range(0, n - win + 1, stride))
            if s[-1] != n - win:
                s.append(n - win)
            return s

        @torch.no_grad()
        def predict_prob(x: np.ndarray) -> np.ndarray:
            # x: (C, H, W) float32 -> (H, W) forest probability; sliding window + TTA.
            C, H, W = x.shape
            Hp, Wp = max(H, 512), max(W, 512)
            if (Hp, Wp) != (H, W):
                xp = np.zeros((C, Hp, Wp), np.float32)
                xp[:, :H, :W] = x
            else:
                xp = x
            acc = np.zeros((Hp, Wp), np.float32)
            cnt = np.zeros((Hp, Wp), np.float32)
            origins = [(y, xx) for y in _starts(Hp, 512, 384)
                       for xx in _starts(Wp, 512, 384)]
            for i in range(0, len(origins), 4):
                chunk = origins[i:i + 4]
                batch = torch.from_numpy(
                    np.stack([xp[:, y:y + 512, xx:xx + 512] for y, xx in chunk])
                ).to(device)
                p = 0
                for fl in [(), (3,), (2,), (2, 3)]:
                    inp = torch.flip(batch, fl) if fl else batch
                    out = model(inp)
                    out = torch.sigmoid(out.float())
                    p = p + (torch.flip(out, fl) if fl else out)
                p = (p / 4.0)[:, 0].cpu().numpy()
                for (y, xx), pi in zip(chunk, p):
                    acc[y:y + 512, xx:xx + 512] += pi
                    cnt[y:y + 512, xx:xx + 512] += 1
            return (acc / np.maximum(cnt, 1))[:H, :W]

        prob = predict_prob(model_input_np)
        probs = torch.from_numpy(prob).unsqueeze(0).unsqueeze(0).to(device)  # (1,1,H,W)

        # Reflectance bands (0-1) as torch tensors for spectral indices downstream.
        red = torch.from_numpy(red_np).to(device)
        green = torch.from_numpy(img[1]).to(device)
        blue = torch.from_numpy(img[2]).to(device)
        nir = torch.from_numpy(nir_np).to(device)
        swir = None  # Colab 5-channel input (R,G,B,NIR,NDVI) has no SWIR band

        # NDVI veto (use reflectance values)
        if enable_ndvi_veto:
            ndvi_t = torch.from_numpy(ndvi_np).unsqueeze(0).unsqueeze(0).to(device)
            probs = torch.where(ndvi_t < ndvi_threshold, torch.zeros_like(probs), probs)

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