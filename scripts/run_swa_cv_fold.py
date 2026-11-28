#!/usr/bin/env python3
"""
Per-fold SWA (2-point: best+last, BatchNorm-recalibrated) and evaluation,
for ONE cross-validation fold. Reuses the exact averaging and BatchNorm
recalibration functions from scripts/experiment2_swa_v2.py (imported, not
re-implemented) -- same methodology as the baseline SWA checkpoint, but
applied strictly within this fold:

  - Averages THIS FOLD's own best.pt + last.pt (never the original
    baseline checkpoints in outputs/checkpoints/classifier_v2/hybrid_v2/).
  - BatchNorm recalibration runs over THIS FOLD's own training images only.
  - Evaluated on THIS FOLD's own validation manifest only -- never the
    original val.csv or test.csv.

Saves the fold's SWA checkpoint, full metrics (PR-AUC, ROC-AUC, accuracy,
precision, recall, specificity, F1, confusion matrix) at the SAME frozen
threshold (0.5) used for the baseline's official test evaluation, and a
predictions CSV.

Usage:
    python scripts/run_swa_cv_fold.py --fold 0
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.experiment2_swa_v2 import average_state_dicts, recalibrate_batchnorm  # noqa: E402
from scripts.train_cv_fold import build_model  # noqa: E402
from src.evaluation.classifier_metrics import compute_metrics_at_threshold  # noqa: E402
from src.training.classifier_dataset import ActiveTBClassifierDataset  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402

logger = get_logger("run_swa_cv_fold")

CV_SPLIT_DIR = PROJECT_ROOT / "data" / "splits" / "tbx11k_binary_v1_cv5"
CV_CHECKPOINT_ROOT = PROJECT_ROOT / "outputs" / "checkpoints" / "classifier_v2_cv"
CV_OUT_DIR = PROJECT_ROOT / "experiments" / "hybrid_cnn_vit_v2_training" / "cross_validation"
FROZEN_THRESHOLD = 0.5  # identical convention to the official baseline test evaluation


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@torch.no_grad()
def collect(model, loader, device):
    model.eval()
    probs, labels = [], []
    for batch in loader:
        images = batch["image"].to(device)
        logits = model(images, return_extras=False)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        labels.append(batch["label"].numpy())
    return np.concatenate(labels), np.concatenate(probs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, required=True, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--config", default="configs/hybrid_cnn_vit_v2.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    hcfg = cfg["hybrid_cnn_vit_v2_training"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    fold = args.fold
    ckpt_dir = CV_CHECKPOINT_ROOT / f"fold{fold}" / "hybrid_v2"
    best_path = ckpt_dir / f"hybrid_v2_fold{fold}_best.pt"
    last_path = ckpt_dir / f"hybrid_v2_fold{fold}_last.pt"
    if not best_path.is_file() or not last_path.is_file():
        logger.error("Fold %d checkpoints not found (expected %s and %s). Run scripts/train_cv_fold.py --fold %d first.",
                      fold, best_path, last_path, fold)
        return 1

    best_md5, last_md5 = md5_of(best_path), md5_of(last_path)
    ckpt_best = torch.load(best_path, map_location=device, weights_only=False)
    ckpt_last = torch.load(last_path, map_location=device, weights_only=False)
    logger.info("Fold %d: best=epoch%d(human %d), last=epoch%d(human %d)",
                fold, ckpt_best["epoch"], ckpt_best["epoch"] + 1, ckpt_last["epoch"], ckpt_last["epoch"] + 1)
    sd_best, sd_last = ckpt_best["model_state_dict"], ckpt_last["model_state_dict"]
    assert set(sd_best.keys()) == set(sd_last.keys()), f"Fold {fold}: checkpoints NOT compatible (key mismatch)."
    for k in sd_best:
        assert sd_best[k].shape == sd_last[k].shape, f"Fold {fold}: checkpoints NOT compatible at {k}."
    logger.info("Fold %d: compatibility confirmed for this fold's own best+last checkpoints.", fold)

    swa_sd = average_state_dicts(sd_best, sd_last)

    processed_dir = resolve_path(hcfg["processed_dir"])
    train_manifest = CV_SPLIT_DIR / f"fold{fold}_train.csv"
    val_manifest = CV_SPLIT_DIR / f"fold{fold}_val.csv"
    train_ds = ActiveTBClassifierDataset(train_manifest, processed_dir, target_size=hcfg["input_size"],
                                          augment=False, normalize_mean=tuple(hcfg["normalize_mean"]),
                                          normalize_std=tuple(hcfg["normalize_std"]))
    train_loader_for_bn = DataLoader(train_ds, batch_size=32, shuffle=False, drop_last=False)
    val_ds = ActiveTBClassifierDataset(val_manifest, processed_dir, target_size=hcfg["input_size"],
                                        augment=False, normalize_mean=tuple(hcfg["normalize_mean"]),
                                        normalize_std=tuple(hcfg["normalize_std"]))
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, drop_last=False)
    logger.info("Fold %d: BatchNorm recalibration will use THIS FOLD's own %d training images only. "
                "Evaluation will use THIS FOLD's own %d validation images only "
                "(original val.csv/test.csv never read).", fold, len(train_ds), len(val_ds))

    swa_model = build_model(hcfg).to(device)
    swa_model.load_state_dict(swa_sd)
    recalibrate_batchnorm(swa_model, train_loader_for_bn, device)

    y_true, probs = collect(swa_model, val_loader, device)
    m = compute_metrics_at_threshold(y_true, probs, threshold=FROZEN_THRESHOLD)

    swa_ckpt_dir = CV_CHECKPOINT_ROOT / f"fold{fold}" / "swa"
    swa_ckpt_dir.mkdir(parents=True, exist_ok=True)
    swa_ckpt_path = swa_ckpt_dir / f"hybrid_v2_fold{fold}_swa_2point_best_last.pt"
    torch.save({
        "fold": fold,
        "swa_method": "2-point average (this fold's own best + last), BN-recalibrated on this fold's own train images",
        "source_checkpoints": {"best": str(best_path.relative_to(PROJECT_ROOT)),
                                "last": str(last_path.relative_to(PROJECT_ROOT)),
                                "best_md5": best_md5, "last_md5": last_md5},
        "model_state_dict": swa_model.state_dict(),
    }, swa_ckpt_path)

    results = {
        "fold": fold,
        "note": "Evaluated on THIS FOLD's own validation manifest only. NOT comparable to, and must not be "
                "merged with, the original held-out TEST set results (PR-AUC 0.9738 etc.) -- those remain "
                "a separate, completed, one-time evaluation.",
        "frozen_threshold": FROZEN_THRESHOLD,
        "train_manifest": str(train_manifest.relative_to(PROJECT_ROOT)),
        "val_manifest": str(val_manifest.relative_to(PROJECT_ROOT)),
        "n_val": int(len(y_true)), "n_positive": int(y_true.sum()), "n_negative": int((1 - y_true).sum()),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "accuracy": m.accuracy, "precision": m.precision, "recall": m.recall,
        "specificity": m.specificity, "f1": m.f1,
        "confusion_matrix": {"tp": m.tp, "tn": m.tn, "fp": m.fp, "fn": m.fn},
        "swa_checkpoint": str(swa_ckpt_path.relative_to(PROJECT_ROOT)),
        "source_checkpoints": {"best_epoch_human": ckpt_best["epoch"] + 1, "last_epoch_human": ckpt_last["epoch"] + 1,
                                "best_md5": best_md5, "last_md5": last_md5},
    }
    CV_OUT_DIR.mkdir(parents=True, exist_ok=True)
    (CV_OUT_DIR / f"fold{fold}_swa_metrics.json").write_text(json.dumps(results, indent=2))

    val_df = pd.read_csv(val_manifest).reset_index(drop=True)
    val_df["true_label"] = y_true.astype(int)
    val_df["predicted_probability"] = probs
    val_df.to_csv(CV_OUT_DIR / f"fold{fold}_swa_predictions.csv", index=False)

    logger.info("Fold %d SWA: PR-AUC=%.4f ROC-AUC=%.4f Acc=%.4f Prec=%.4f Rec=%.4f Spec=%.4f F1=%.4f",
                fold, results["pr_auc"], results["roc_auc"], results["accuracy"], results["precision"],
                results["recall"], results["specificity"], results["f1"])
    logger.info("Outputs: %s, %s, %s", swa_ckpt_path, CV_OUT_DIR / f"fold{fold}_swa_metrics.json",
                CV_OUT_DIR / f"fold{fold}_swa_predictions.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
