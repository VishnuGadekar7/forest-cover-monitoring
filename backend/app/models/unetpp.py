"""
UNet++ Architecture
====================
smp.UnetPlusPlus with a ResNet-34 encoder. Nested skip pathways give
rich feature reuse across decoder stages, which helps on small forest
patches embedded in complex backgrounds.
"""

try:
    import segmentation_models_pytorch as smp
except ImportError as e:
    raise ImportError(
        "segmentation-models-pytorch is required for UNetPlusPlus. "
        "Install it with: pip install segmentation-models-pytorch"
    ) from e

import torch.nn as nn


def build_model(
    in_channels: int = 5,        # Sentinel-2: R, G, B, NIR + NDVI (5 channels, matches training)
    out_channels: int = 1,
    encoder_name: str = "resnet34",
    encoder_weights: str = None,  # ModelLoader injects trained .pth weights
) -> nn.Module:
    """
    Build an empty UNet++ skeleton ready to receive trained state_dict.

    Args:
        in_channels:      Number of input bands (5 for RGB + NIR + NDVI).
        out_channels:     1 for binary forest / non-forest mask.
        encoder_name:     ResNet variant (resnet34).
        encoder_weights:  None — weights injected by ModelLoader.

    Returns:
        nn.Module ready to receive the trained state_dict.
    """
    model = smp.UnetPlusPlus(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=out_channels,
        activation=None,   # Raw logits — sigmoid applied during inference
    )
    return model
