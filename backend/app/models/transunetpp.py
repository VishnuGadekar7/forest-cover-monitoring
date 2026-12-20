"""
TransUNet++ Architecture
=========================
Conv encoder → Transformer bottleneck → UNet++ nested decoder, with
attention gates on every skip connection. Matches the training pipeline's
`transunetpp` configuration exactly.

This is a custom PyTorch implementation (not segmentation-models-pytorch).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ── Building Blocks ───────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    """Two consecutive (Conv → BN → ReLU) layers."""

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


class AttentionGate(nn.Module):
    """Attention gate that suppresses irrelevant background activations."""

    def __init__(self, f_g: int, f_l: int, f_int: int):
        super().__init__()
        self.w_g = nn.Sequential(nn.Conv2d(f_g, f_int, 1), nn.BatchNorm2d(f_int))
        self.w_x = nn.Sequential(nn.Conv2d(f_l, f_int, 1), nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(nn.Conv2d(f_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        g1 = self.w_g(g)
        x1 = self.w_x(x)
        psi = self.relu(g1 + x1)
        psi = self.psi(psi)
        return x * psi


class NestedBlock(nn.Module):
    """UNet++ nested block: ConvBlock over concatenated inputs."""

    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = ConvBlock(cin, cout)

    def forward(self, *inputs: torch.Tensor) -> torch.Tensor:
        return self.conv(torch.cat(inputs, dim=1))


class TransformerBottleneck(nn.Module):
    """Transformer encoder applied to flattened feature map tokens."""

    def __init__(self, ch: int, num_layers: int = 4, num_heads: int = 8,
                 mlp_ratio: float = 4.0, max_hw: int = 64):
        super().__init__()
        self.pos_embed = nn.Parameter(torch.zeros(1, max_hw * max_hw, ch))
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=ch, nhead=num_heads,
            dim_feedforward=int(ch * mlp_ratio),
            batch_first=True, activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)
        n = tokens.shape[1]
        tokens = tokens + self.pos_embed[:, :n, :]
        tokens = self.encoder(tokens)
        return tokens.transpose(1, 2).reshape(b, c, h, w)


# ── Full Model ────────────────────────────────────────────────────────────

class TransUNetPlusPlus(nn.Module):
    """Conv encoder → Transformer bottleneck → UNet++ nested decoder."""

    def __init__(self, in_ch: int = 4, num_classes: int = 1, base: int = 32,
                 tr_layers: int = 4, tr_heads: int = 8, max_hw: int = 64):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.pool = nn.MaxPool2d(2)

        self.enc0 = ConvBlock(in_ch, c[0])
        self.enc1 = ConvBlock(c[0], c[1])
        self.enc2 = ConvBlock(c[1], c[2])
        self.enc3 = ConvBlock(c[2], c[3])

        self.bottleneck_proj_in = nn.Conv2d(c[3], c[3], 1)
        self.transformer = TransformerBottleneck(
            c[3], num_layers=tr_layers, num_heads=tr_heads, max_hw=max_hw
        )

        up = lambda cin, cout: nn.ConvTranspose2d(cin, cout, 2, stride=2)

        self.att01 = AttentionGate(c[0], c[0], c[0] // 2)
        self.up01 = up(c[1], c[0])
        self.x01 = NestedBlock(c[0] * 2, c[0])

        self.att11 = AttentionGate(c[1], c[1], c[1] // 2)
        self.up11 = up(c[2], c[1])
        self.x11 = NestedBlock(c[1] * 2, c[1])

        self.att21 = AttentionGate(c[2], c[2], c[2] // 2)
        self.up21 = up(c[3], c[2])
        self.x21 = NestedBlock(c[2] * 2, c[2])

        self.att02 = AttentionGate(c[0], c[0], c[0] // 2)
        self.up02 = up(c[1], c[0])
        self.x02 = NestedBlock(c[0] * 3, c[0])

        self.att12 = AttentionGate(c[1], c[1], c[1] // 2)
        self.up12 = up(c[2], c[1])
        self.x12 = NestedBlock(c[1] * 3, c[1])

        self.att03 = AttentionGate(c[0], c[0], c[0] // 2)
        self.up03 = up(c[1], c[0])
        self.x03 = NestedBlock(c[0] * 4, c[0])

        self.head = nn.Conv2d(c[0], num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x00 = self.enc0(x)
        x10 = self.enc1(self.pool(x00))
        x20 = self.enc2(self.pool(x10))
        x30 = self.enc3(self.pool(x20))
        x30 = self.transformer(self.bottleneck_proj_in(x30))

        u = self.up01(x10)
        x01 = self.x01(self.att01(u, x00), u)

        u = self.up11(x20)
        x11 = self.x11(self.att11(u, x10), u)

        u = self.up21(x30)
        x21 = self.x21(self.att21(u, x20), u)

        u = self.up02(x11)
        x02 = self.x02(self.att02(u, x00), x01, u)

        u = self.up12(x21)
        x12 = self.x12(self.att12(u, x10), x11, u)

        u = self.up03(x12)
        x03 = self.x03(self.att03(u, x00), x01, x02, u)

        return self.head(x03)


def build_model(
    in_channels: int = 5,        # Sentinel-2: R, G, B, NIR + NDVI (5 channels, matches training)
    out_channels: int = 1,
    base: int = 32,
    tr_layers: int = 4,
    tr_heads: int = 8,
    max_hw: int = 64,
) -> nn.Module:
    """
    Build TransUNet++ skeleton ready to receive trained state_dict.

    Args:
        in_channels:   Number of input bands (5 for RGB + NIR + NDVI).
        out_channels:  1 for binary forest / non-forest mask.
        base:          Base channel width (32).
        tr_layers:     Transformer encoder layers (4).
        tr_heads:      Transformer attention heads (8).
        max_hw:        Max H*W for positional embeddings (64 for 512px input
                       after 3 poolings → 64×64).

    Returns:
        nn.Module ready to receive the trained state_dict.
    """
    return TransUNetPlusPlus(
        in_ch=in_channels,
        num_classes=out_channels,
        base=base,
        tr_layers=tr_layers,
        tr_heads=tr_heads,
        max_hw=max_hw,
    )
