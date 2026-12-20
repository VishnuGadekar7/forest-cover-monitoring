"""
Model Loader — Singleton Pattern
==================================
Loads the selected segmentation model ONCE at application startup and
caches it for the lifetime of the process. Thread-safe via Python's GIL
combined with the single-initialisation guard.

Supported model keys:
  - "attention_unet"  (default)  — custom Attention U-Net (PyTorch)
  - "resnet_unet"     — smp.Unet(resnet34) (PyTorch)
  - "unet"            — alias for resnet_unet (smp.Unet resnet34)
  - "unetpp"          — smp.UnetPlusPlus(resnet34) (PyTorch)
  - "unetpp_attn"     — smp.UnetPlusPlus(resnet34, SCSE attention) (PyTorch)
  - "transnet"        — custom TransNet (PyTorch)
  - "trans_unet"      — smp.Unet(MiT-B1 encoder) (PyTorch)
  - "transunetpp"     — custom TransUNet++ (Conv encoder + Transformer bottleneck + UNet++ decoder)

Configuration via environment variables:
  MODEL_NAME   : which architecture to load (default: attention_unet)
  MODEL_WEIGHTS: path to the .pth state-dict file (optional; random if absent)
  DEVICE       : "cuda" | "cpu" | "auto" (default: auto)
"""

import os
import logging
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn

logging.basicConfig(level=logging.INFO)

logger = logging.getLogger(__name__)

# Map of registered PyTorch model names → their build_model factories
_MODEL_REGISTRY: dict[str, str] = {
    "attention_unet": "app.models.attention_unet",
    "resnet_unet":    "app.models.resnet_unet",
    "unet":           "app.models.resnet_unet",   # smp.Unet(resnet34) — same skeleton as resnet_unet
    "unetpp":         "app.models.unetpp",
    "unetpp_attn":    "app.models.unetpp_attn",
    "transnet":       "app.models.transnet",
    "trans_unet":     "app.models.trans_unet",
    "transunetpp":    "app.models.transunetpp",
}

WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights"

def _resolve_device(preference: str) -> torch.device:
    if preference == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(preference)


def _unwrap_state_dict(state_dict: dict) -> dict:
    """Return the raw weight dict from common checkpoint wrappers.

    Handles checkpoints saved under 'model_state_dict', 'model_state', or
    'state_dict' keys, as well as raw state-dicts.
    """
    for wrapper in ("model_state_dict", "model_state", "state_dict"):
        if wrapper in state_dict and isinstance(state_dict[wrapper], dict):
            return state_dict[wrapper]
    return state_dict


def _detect_input_channels(state_dict: dict) -> Optional[int]:
    """Inspect state_dict to find the expected input channels of the first conv layer.

    Handles both flat state_dicts and checkpoints wrapped under 'model_state' /
    'model_state_dict' / 'state_dict' keys.

    Looks for the first 4D weight tensor (conv weight: [out, in, kH, kW])
    where in is 3, 4, or 5. State dicts are ordered, so the first match is
    typically the model's input conv layer.
    """
    state_dict = _unwrap_state_dict(state_dict)
    for key, value in state_dict.items():
        if isinstance(value, dict):
            found = _detect_input_channels(value)
            if found is not None:
                return found
        if key.endswith(".weight") and getattr(value, "ndim", None) == 4:
            in_ch = int(value.shape[1])
            if in_ch in (3, 4, 5):
                return in_ch
    return None


def _import_and_build(model_name: str, device: torch.device, in_channels: int = 4) -> nn.Module:
    """Dynamically import the requested PyTorch model module and call build_model()."""
    if model_name not in _MODEL_REGISTRY:
        raise ValueError(
            f"Unknown model '{model_name}'. "
            f"Available: {list(_MODEL_REGISTRY.keys())}"
        )
    import importlib
    module = importlib.import_module(_MODEL_REGISTRY[model_name])
    model: nn.Module = module.build_model(in_channels=in_channels)
    return model.to(device)


def _load_weights(model: nn.Module, weights_path: Optional[Path], device: torch.device) -> int:
    """Load pretrained PyTorch weights if a .pth file exists.

    Returns the detected input channel count (or None if no weights).
    """
    if weights_path and weights_path.exists():
        state_dict = torch.load(str(weights_path), map_location=device)
        # Handle both raw state_dicts and checkpoint dicts with 'model_state_dict' key
        state_dict = _unwrap_state_dict(state_dict)
        model.load_state_dict(state_dict, strict=True)
        logger.info(f"Loaded weights from {weights_path}")
        return _detect_input_channels(state_dict)
    else:
        logger.warning(
            "No weight file found -- running with random initialisation. "
            "Place your .pth or .h5 file in backend/weights/ to enable real inference."
        )
        return None


class ModelLoader:
    """
    Manages loading and caching of different segmentation models.
    Supports all 8 architectures: attention_unet, resnet_unet, unet,
    unetpp, unetpp_attn, transnet, trans_unet, transunetpp.
    """
    _instances: dict[str, "ModelLoader"] = {}

    def __init__(self, model_name: str):
        self.model_name = model_name
        device_pref = os.getenv("DEVICE", "auto")
        
        # Determine weight file
        weights_dir = Path(__file__).resolve().parents[2] / "weights"
        
        # Map of model names to expected weight filenames
        weight_map = {
            "attention_unet": "attention_unet_best.h5",
            "resnet_unet": "resnet_unet.pth",
            "unet": "resnet_unet.pth",          # shares skeleton with resnet_unet
            "unetpp": "unetpp.pth",
            "unetpp_attn": "unetpp_attn.pth",
            "trans_unet": "trans_unet.pth",
            "transnet": "transnet.pth",
            "transunetpp": "transunetpp.pth",
        }
        
        specific_weight = weight_map.get(model_name)
        weights_path = weights_dir / specific_weight if specific_weight else None
        
        # Fallback logic: If weights don't exist, log warning
        if weights_path and not weights_path.exists():
            logger.warning(f"Weights for {model_name} not found at {weights_path}. Inference will be untrained.")
            weights_path = None

        self.is_keras = False

        # ---------------------------------------------------------
        # Keras / TensorFlow Model Loading Block
        # ---------------------------------------------------------
        if weights_path and weights_path.suffix in [".h5", ".keras"]:
            # print("DEBUG: loading keras model. model path:", weights_path)
            logger.info(f"Detected Keras weights from {weights_path}")
            
            try:
                # 1. Route to the correct Keras architecture
                if model_name == "attention_unet":
                    logger.info("Building fresh Keras Attention U-Net architecture...")
                    from app.models.keras_unet import build_keras_unet
                    self.model = build_keras_unet()                    
                else:
                    raise ValueError(f"Unknown Keras model '{model_name}'.")

                # 2. Inject the weights into the routed model
                logger.info(f"📥 Loading weights from {weights_path} into {model_name}...")
                self.model.load_weights(str(weights_path))
                logger.info("Successfully injected weights into Keras model.")
                
            except Exception as e:
                logger.error(f"Failed to load Keras model/weights: {e}")
                raise e

            self.is_keras = True
            self.device = "tf-auto"
            self.expected_in_ch = 4
            return

        # ---------------------------------------------------------
        # PyTorch Model Loading Block
        # ---------------------------------------------------------
        self.device = _resolve_device(device_pref)
        logger.info(f"Loading PyTorch model {model_name} on {self.device}...")

        # Dry-run: load state_dict to detect expected input channels
        # before building the model, so we pass the right in_channels.
        state_dict = None
        if weights_path and weights_path.exists():
            state_dict = torch.load(str(weights_path), map_location=self.device)
            state_dict = _unwrap_state_dict(state_dict)
            expected_in_ch = _detect_input_channels(state_dict)
            if expected_in_ch is not None:
                logger.info(f"Checkpoint expects {expected_in_ch} input channels")
        else:
            expected_in_ch = None

        # Build model with detected input channels (default 4)
        build_in_ch = expected_in_ch if expected_in_ch is not None else 4
        self.model = _import_and_build(model_name, self.device, in_channels=build_in_ch)
        self.expected_in_ch = build_in_ch

        # Load weights into the correctly-built model
        if state_dict is not None:
            self.model.load_state_dict(state_dict, strict=True)
            logger.info(f"Loaded weights from {weights_path}")

        self.model.eval()

    @classmethod
    def get_model(cls, model_name: str = None) -> "ModelLoader":
        """Get or create a model instance by name. Defaults to attention_unet."""
        if model_name is None:
            model_name = os.getenv("MODEL_NAME", "attention_unet")
            
        if model_name not in cls._instances:
            cls._instances[model_name] = cls(model_name)
        return cls._instances[model_name]

    @classmethod
    def get_instance(cls) -> "ModelLoader":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance
