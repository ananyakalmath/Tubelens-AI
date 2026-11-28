"""
Segmentation losses for U-Net training (Prompt 11, Task 7).

Both losses operate on raw logits (shape [N, C, H, W]) and integer class
targets (shape [N, H, W], values in [0, C)) — matching the project's mask
convention (0=background, 1=left lung, 2=right lung).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """Multi-class generalized Dice loss (mean of the per-class Dice loss,
    softmax applied internally). `smooth` avoids division by zero when a
    class is absent from both prediction and target in a batch."""

    def __init__(self, num_classes: int = 3, smooth: float = 1.0, ignore_background: bool = False):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth
        self.ignore_background = ignore_background

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        target_onehot = F.one_hot(target.long(), num_classes=self.num_classes).permute(0, 3, 1, 2).float()

        dims = (0, 2, 3)
        intersection = torch.sum(probs * target_onehot, dim=dims)
        cardinality = torch.sum(probs + target_onehot, dim=dims)
        dice_per_class = (2.0 * intersection + self.smooth) / (cardinality + self.smooth)

        start = 1 if self.ignore_background else 0
        return 1.0 - dice_per_class[start:].mean()


class CombinedDiceCrossEntropyLoss(nn.Module):
    """Weighted sum of DiceLoss and CrossEntropyLoss — Dice directly
    optimizes region overlap (robust to class imbalance between the large
    background and the two lung classes), CrossEntropy provides a smoother,
    better-conditioned gradient early in training. Standard combination for
    medical image segmentation."""

    def __init__(self, num_classes: int = 3, dice_weight: float = 0.5, ce_weight: float = 0.5,
                 class_weights: list[float] | None = None):
        super().__init__()
        self.dice = DiceLoss(num_classes=num_classes)
        weight_tensor = torch.tensor(class_weights, dtype=torch.float32) if class_weights else None
        self.ce = nn.CrossEntropyLoss(weight=weight_tensor)
        self.dice_weight = dice_weight
        self.ce_weight = ce_weight

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> dict[str, torch.Tensor]:
        dice_loss = self.dice(logits, target)
        ce_loss = self.ce(logits, target.long())
        total = self.dice_weight * dice_loss + self.ce_weight * ce_loss
        return {"total": total, "dice": dice_loss, "ce": ce_loss}
