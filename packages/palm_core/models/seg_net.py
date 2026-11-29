"""Lightweight ResNet34-UNet with Squeeze-and-Excitation decoder for palm-line segmentation.

Design goals:
- Compact (~24.4M params, ~93 MB FP32, <50 MB ONNX FP16) vs v1's 907 MB bloated model.
- Outputs raw logits (B, 1, H, W) so training uses numerically stable BCEWithLogitsLoss + Dice + clDice.
- Clean ONNX export with standard Conv/BN/ReLU/Upsample ops (dynamic batch or fixed 512x512).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34


class SEBlock(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(x)


class DecoderBlock(nn.Module):
    """Bilinear upsample + skip concat + DoubleConv + SE attention."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch + skip_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.se = SEBlock(out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor | None = None) -> torch.Tensor:
        if skip is not None:
            x = F.interpolate(x, size=skip.shape[2:], mode="bilinear", align_corners=False)
            x = torch.cat([x, skip], dim=1)
        else:
            x = F.interpolate(x, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.se(self.conv(x))


class ResNet34UNet(nn.Module):
    """ResNet34 encoder + lightweight SE-UNet decoder returning raw segmentation logits."""

    def __init__(self, out_channels: int = 1, pretrained: bool = True) -> None:
        super().__init__()
        weights = ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = resnet34(weights=weights)

        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu)  # 64, H/2
        self.maxpool = backbone.maxpool  # H/4
        self.enc1 = backbone.layer1  # 64, H/4
        self.enc2 = backbone.layer2  # 128, H/8
        self.enc3 = backbone.layer3  # 256, H/16
        self.enc4 = backbone.layer4  # 512, H/32

        # Compact dilated multi-scale bottleneck (much lighter than 2048-ch ASPP)
        self.bottleneck = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=3, padding=2, dilation=2, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=4, dilation=4, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
        )

        self.dec4 = DecoderBlock(256, 256, 192)  # H/16
        self.dec3 = DecoderBlock(192, 128, 128)  # H/8
        self.dec2 = DecoderBlock(128, 64, 64)    # H/4
        self.dec1 = DecoderBlock(64, 64, 48)     # H/2

        self.final_block = nn.Sequential(
            nn.Conv2d(48, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_hw = x.shape[2:]
        s0 = self.stem(x)       # H/2, 64
        e1 = self.enc1(self.maxpool(s0))  # H/4, 64
        e2 = self.enc2(e1)      # H/8, 128
        e3 = self.enc3(e2)      # H/16, 256
        e4 = self.enc4(e3)      # H/32, 512

        b = self.bottleneck(e4)
        d4 = self.dec4(b, e3)
        d3 = self.dec3(d4, e2)
        d2 = self.dec2(d3, e1)
        d1 = self.dec1(d2, s0)

        out = F.interpolate(d1, size=input_hw, mode="bilinear", align_corners=False)
        return self.final_block(out)
