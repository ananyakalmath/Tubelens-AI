"""
Training-curve visualization for U-Net experiments (Prompt 12).

Plots are generated directly from a trainer's `EpochRecord` history — no
metric here is anything other than what was actually logged during
training. Validation curves are explicitly labeled "pseudo-label dice
agreement", matching the same framing used everywhere else in this
project's segmentation evaluation code.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt


def save_training_curves(history: list, out_path: Path) -> None:
    """`history` is a list of EpochRecord (or any object with the same
    attribute names) as produced by SegmentationTrainer.fit()."""
    epochs = [r.epoch for r in history]
    train_loss = [r.train_loss_total for r in history]
    val_loss = [r.val_loss_total for r in history]
    val_dice_lungs = [r.val_mean_dice_lungs for r in history]
    val_dice_bg = [r.val_dice_background for r in history]
    best_epochs = [r.epoch for r in history if r.is_best]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].plot(epochs, train_loss, label="train loss", color="tab:blue")
    axes[0].plot(epochs, val_loss, label="val loss", color="tab:orange")
    for be in best_epochs:
        axes[0].axvline(be, color="green", alpha=0.15, linewidth=4)
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss (Dice + CrossEntropy)")
    axes[0].set_title("Training / validation loss")
    axes[0].legend(fontsize=8)

    axes[1].plot(epochs, val_dice_lungs, label="val pseudo-label dice (mean of left+right lung)",
                 color="tab:red")
    axes[1].plot(epochs, val_dice_bg, label="val pseudo-label dice (background)",
                 color="tab:gray", linestyle="--")
    for be in best_epochs:
        axes[1].axvline(be, color="green", alpha=0.15, linewidth=4)
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("Dice (pseudo-label agreement, NOT verified accuracy)")
    axes[1].set_title("Validation pseudo-label agreement")
    axes[1].set_ylim(0, 1)
    axes[1].legend(fontsize=7)

    fig.suptitle("U-Net training curves — green bands mark new-best checkpoints", fontsize=10)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
