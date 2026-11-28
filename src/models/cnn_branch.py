"""
Compact, from-scratch ResNet-style CNN branch for the Hybrid CNN-ViT
classifier (Phase 5, Task 2). No pretrained weights anywhere - every layer
is randomly initialized, matching the project's U-Net/GAN precedent.

Half the channel width of standard ResNet-18 (32->64->128->256 instead of
64->128->256->512), sized for ~6,600 training images with only ~450-530
positive examples rather than ImageNet-scale data. See
experiments/hybrid_cnn_vit_design/architecture_design_report.md for the
full design rationale.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    """Standard (non-bottleneck) residual block: two 3x3 convs with a
    skip connection. A 1x1 conv projects the shortcut when the stride or
    channel count changes between input and output."""

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride,
                                padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1,
                                padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.shortcut: nn.Module
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + identity)


class CNNBranch(nn.Module):
    """Compact ResNet-style feature extractor.

    Input:  (B, in_channels, input_size, input_size)
    Output: (B, feature_dim) after global average pooling.

    With the default `base_channels=32` and 4 stages of 2 blocks each,
    a 224x224 input produces a 7x7x256 feature map before pooling
    (stride 32 total: stem stride 4, then 3 further stride-2 stages).
    """

    def __init__(self, in_channels: int = 3, base_channels: int = 32,
                 stage_blocks: tuple[int, int, int, int] = (2, 2, 2, 2)):
        super().__init__()
        if len(stage_blocks) != 4:
            raise ValueError(f"stage_blocks must have exactly 4 entries, got {stage_blocks}")

        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        channels = [base_channels, base_channels * 2, base_channels * 4, base_channels * 8]
        self.stage1 = self._make_stage(base_channels, channels[0], stage_blocks[0], stride=1)
        self.stage2 = self._make_stage(channels[0], channels[1], stage_blocks[1], stride=2)
        self.stage3 = self._make_stage(channels[1], channels[2], stage_blocks[2], stride=2)
        self.stage4 = self._make_stage(channels[2], channels[3], stage_blocks[3], stride=2)

        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.feature_dim = channels[3]

    @staticmethod
    def _make_stage(in_channels: int, out_channels: int, n_blocks: int, stride: int) -> nn.Sequential:
        blocks = [BasicBlock(in_channels, out_channels, stride=stride)]
        for _ in range(n_blocks - 1):
            blocks.append(BasicBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*blocks)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.global_pool(x)
        return torch.flatten(x, 1)
