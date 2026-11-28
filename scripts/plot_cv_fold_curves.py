#!/usr/bin/env python3
"""
Read-only plotting of ONE cross-validation fold's already-recorded
training history (outputs/checkpoints/classifier_v2_cv/fold{N}/hybrid_v2/
hybrid_v2_fold{N}_history.json). Loads no checkpoint, runs no inference,
trains nothing -- same pattern as scripts/plot_training_curves_v2.py,
applied per fold.

Usage:
    python scripts/plot_cv_fold_curves.py --fold 0
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CV_CHECKPOINT_ROOT = PROJECT_ROOT / "outputs" / "checkpoints" / "classifier_v2_cv"
CV_OUT_DIR = PROJECT_ROOT / "experiments" / "hybrid_cnn_vit_v2_training" / "cross_validation"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=[0, 1, 2, 3, 4])
    args = parser.parse_args()
    fold = args.fold

    history_path = CV_CHECKPOINT_ROOT / f"fold{fold}" / "hybrid_v2" / f"hybrid_v2_fold{fold}_history.json"
    if not history_path.is_file():
        print(f"ERROR: {history_path} not found. Has fold {fold} been trained?", file=sys.stderr)
        return 1

    CV_OUT_DIR.mkdir(parents=True, exist_ok=True)
    data = json.loads(history_path.read_text())
    hist = data["history"]
    best_epoch = data["best_epoch"]
    epochs = [r["epoch"] for r in hist]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.plot(epochs, [r["train_loss"] for r in hist], label="train_loss (total)", color="tab:blue")
    ax.plot(epochs, [r["val_loss"] for r in hist], label="val_loss", color="tab:orange")
    ax.plot(epochs, [r["train_main_loss"] for r in hist], label="train_main_loss", color="tab:blue", linestyle=":")
    ax.axvline(best_epoch, color="green", linestyle="--", linewidth=1, label=f"best epoch ({best_epoch+1})")
    ax.set_xlabel("epoch (0-indexed)"); ax.set_ylabel("loss")
    ax.set_title(f"Fold {fold}: Loss curves (this fold's own train/val only)")
    ax.legend(fontsize=7)

    ax = axes[1]
    ax.plot(epochs, [r["val_pr_auc"] for r in hist], label="val PR-AUC (this fold)", color="tab:red")
    ax.axvline(best_epoch, color="green", linestyle="--", linewidth=1, label=f"best epoch ({best_epoch+1})")
    ax.set_xlabel("epoch"); ax.set_ylabel("PR-AUC")
    ax.set_title(f"Fold {fold}: Validation PR-AUC (this fold's own validation only)")
    ax.set_ylim(0.3, 1.0)
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = CV_OUT_DIR / f"fold{fold}_loss_curves.png"
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
