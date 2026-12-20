"""
Attention U-Net Architecture
=============================
Standard U-Net augmented with Attention Gates before each skip connection.
Attention gates suppress irrelevant background activations, which substantially
improves segmentation accuracy for small objects (e.g. forest patches at the
boundary of deforestation fronts).

Reference: Oktay et al. 2018 — "Attention U-Net: Learning Where to Look for
           the Pancreas" (https://arxiv.org/abs/1804.03999)

This implementation matches the checkpoint key naming in
`backend/weights/attention_unet.pt` (5-channel: R, G, B, NIR, NDVI).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionGate(nn.Module):
    """
    Soft attention gate that learns to focus on salient regions.
    Takes gating signal g (from decoder) and skip connection x (from encoder).
    Checkpoint key naming: attN.w_g.0, attN.w_x.0, attN.psi.0
    """

    def __init__(self, F_g: int, F_l: int, F_int: int):
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(F_g, F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(F_l, F_int, kernel_size=1, bias=True),
            nn.BatchNorm2d(F_int),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(F_int, 1, kernel_size=1, bias=True),
            nn.BatchNorm2d(1),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.w_g(g)
        x1 = self.w_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class ConvBlock(nn.Module):
    """Two consecutive (Conv → BN → ReLU) → (Conv → BN) layers."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class AttentionUNet(nn.Module):
    """
    Attention U-Net for binary forest segmentation.
    Matches the checkpoint key naming in `backend/weights/attention_unet.pt`.

    Args:
        in_channels:  Number of input image channels (5 for RGB + NIR + NDVI).
        num_classes:  Number of output channels (1 for binary mask).
        base:         Base channel width (32 → channels [32, 64, 128, 256, 512]).
    """

    def __init__(
        self,
        in_channels: int = 5,
        num_classes: int = 1,
        base: int = 32,
    ):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8, base * 16]
        self.pool = nn.MaxPool2d(2)
        self.enc1 = ConvBlock(in_channels, c[0])
        self.enc2 = ConvBlock(c[0], c[1])
        self.enc3 = ConvBlock(c[1], c[2])
        self.enc4 = ConvBlock(c[2], c[3])
        self.bottleneck = ConvBlock(c[3], c[4])

        self.up4 = nn.ConvTranspose2d(c[4], c[3], 2, stride=2)
        self.att4 = AttentionGate(c[3], c[3], c[3] // 2)
        self.dec4 = ConvBlock(c[4], c[3])

        self.up3 = nn.ConvTranspose2d(c[3], c[2], 2, stride=2)
        self.att3 = AttentionGate(c[2], c[2], c[2] // 2)
        self.dec3 = ConvBlock(c[3], c[2])

        self.up2 = nn.ConvTranspose2d(c[2], c[1], 2, stride=2)
        self.att2 = AttentionGate(c[1], c[1], c[1] // 2)
        self.dec2 = ConvBlock(c[2], c[1])

        self.up1 = nn.ConvTranspose2d(c[1], c[0], 2, stride=2)
        self.att1 = AttentionGate(c[0], c[0], c[0] // 2)
        self.dec1 = ConvBlock(c[1], c[0])

        self.head = nn.Conv2d(c[0], num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))

        d4 = self.up4(b)
        d4 = self.dec4(torch.cat([d4, self.att4(d4, e4)], dim=1))

        d3 = self.up3(d4)
        d3 = self.dec3(torch.cat([d3, self.att3(d3, e3)], dim=1))

        d2 = self.up2(d3)
        d2 = self.dec2(torch.cat([d2, self.att2(d2, e2)], dim=1))

        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, self.att1(d1, e1)], dim=1))

        return self.head(d1)


def build_model(in_channels: int = 5, num_classes: int = 1) -> AttentionUNet:
    """Factory function — returns an Attention U-Net instance.

    Args:
        in_channels:  Number of input image channels (5 for RGB + NIR + NDVI).
        num_classes:  Number of output channels (1 for binary mask).
    """
    return AttentionUNet(in_channels=in_channels, num_classes=num_classes)
