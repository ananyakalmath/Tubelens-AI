#!/usr/bin/env python3
"""
Read-only plotting of the ALREADY-RECORDED V2 training history
(outputs/checkpoints/classifier_v2/hybrid_v2/hybrid_v2_history.json).
Loads no checkpoint, runs no inference, trains nothing — purely renders
numbers already written to disk during the approved training run.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = PROJECT_ROOT / "experiments" / "hybrid_cnn_vit_v2_training" / "improvement_audit"
HISTORY_PATH = PROJECT_ROOT / "outputs/checkpoints/classifier_v2/hybrid_v2/hybrid_v2_history.json"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(HISTORY_PATH.read_text())
    hist = data["history"]
    best_epoch = data["best_epoch"]
    epochs = [r["epoch"] for r in hist]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))

    ax = axes[0, 0]
    ax.plot(epochs, [r["train_loss"] for r in hist], label="train_loss (total)", color="tab:blue")
    ax.plot(epochs, [r["val_loss"] for r in hist], label="val_loss", color="tab:orange")
    ax.plot(epochs, [r["train_main_loss"] for r in hist], label="train_main_loss", color="tab:blue", linestyle=":")
    ax.axvline(best_epoch, color="green", linestyle="--", linewidth=1, label=f"best epoch ({best_epoch+1})")
    ax.set_xlabel("epoch (0-indexed)"); ax.set_ylabel("loss"); ax.set_title("Loss curves")
    ax.legend(fontsize=7)

    ax = axes[0, 1]
    ax.plot(epochs, [r["val_pr_auc"] for r in hist], label="val PR-AUC (fused, model-selection metric)", color="tab:red")
    ax.plot(epochs, [r["val_pr_auc_cnn_branch"] for r in hist], label="val PR-AUC (CNN-only ablation probe)", color="tab:blue", alpha=0.7)
    ax.plot(epochs, [r["val_pr_auc_vit_branch"] for r in hist], label="val PR-AUC (ViT aux-head probe)", color="tab:green", alpha=0.7)
    ax.axvline(best_epoch, color="green", linestyle="--", linewidth=1, label=f"best epoch ({best_epoch+1})")
    ax.axhline(0.98, color="black", linestyle=":", linewidth=1, label="target 0.98")
    ax.set_xlabel("epoch"); ax.set_ylabel("PR-AUC"); ax.set_title("Validation PR-AUC curves")
    ax.set_ylim(0.5, 1.0)
    ax.legend(fontsize=7)

    ax = axes[1, 0]
    ax.plot(epochs, [r["cnn_lr"] for r in hist], label="cnn_lr", color="tab:blue")
    ax.plot(epochs, [r["vit_lr"] for r in hist], label="vit_lr", color="tab:green")
    ax.axvline(best_epoch, color="green", linestyle="--", linewidth=1)
    ax.set_xlabel("epoch"); ax.set_ylabel("learning rate"); ax.set_title("LR schedule (warmup + cosine)")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    ax.plot(epochs, [r["cnn_feature_std_val"] for r in hist], label="CNN feature std (val)", color="tab:blue")
    ax.plot(epochs, [r["vit_feature_std_pre_norm_val"] for r in hist], label="ViT feature std, pre-norm (val)", color="tab:green")
    ax.plot(epochs, [r["gate_mean"] for r in hist], label="gate mean (train)", color="tab:purple")
    ax.axvline(best_epoch, color="green", linestyle="--", linewidth=1)
    ax.set_xlabel("epoch"); ax.set_ylabel("value"); ax.set_title("Feature std + gate mean over training")
    ax.legend(fontsize=7)

    fig.suptitle("Hybrid CNN-ViT V2 — full training history (58 epochs, early-stopped; best=epoch %d)" % (best_epoch + 1), fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "training_curves.png", dpi=150)
    plt.close(fig)
    print(f"Wrote {OUT_DIR / 'training_curves.png'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
