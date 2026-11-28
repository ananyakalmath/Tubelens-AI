#!/usr/bin/env python3
"""
OFFICIAL, FINAL test-set evaluation of the SELECTED TUBELENS model:
Original Hybrid V2 + 2-point SWA
(outputs/checkpoints/classifier_v2_experiments/swa/hybrid_v2_swa_2point_best_last.pt).

This is the one-time official evaluation, not an experiment. It:
  1. Verifies the checkpoint MD5 against the hash recorded and re-verified
     throughout this project's prior sessions. Stops if it does not match.
  2. Loads the existing model configuration and uses the FROZEN,
     pre-specified threshold of 0.5 (NOT re-derived, NOT the 0.475
     analysis recommendation, which was never applied).
  3. Re-verifies test-split shape (944 images: 76 positive / 868
     negative) and zero train/val/test leakage before touching any image.
  4. Evaluates the test split in inference mode, exactly once.
  5. Saves predictions, metrics, and a final report.

Supports `--split val` as an internal DRY-RUN mode only, to validate this
script's own correctness against already-known validation numbers
(PR-AUC 0.9785 etc. from experiment2_swa_metrics.json) BEFORE the one
real, official `--split test` invocation. The dry run is clearly logged
as such and writes to a separate `_dry_run` output path.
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

from src.evaluation.classifier_metrics import compute_metrics_at_threshold  # noqa: E402
from src.models.hybrid_cnn_vit_v2 import HybridCNNViTV2  # noqa: E402
from src.training.classifier_dataset import ActiveTBClassifierDataset  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402

logger = get_logger("run_official_test_evaluation_swa")

SELECTED_CKPT = PROJECT_ROOT / "outputs/checkpoints/classifier_v2_experiments/swa/hybrid_v2_swa_2point_best_last.pt"
EXPECTED_CKPT_MD5 = "66976cd63e4d2cd5894c693fff841e3b"
FROZEN_THRESHOLD = 0.5
EXPECTED_TEST = {"total": 944, "positive": 76, "negative": 868}

OUT_DIR = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/final_evaluation_swa_model"
ORIGINAL_TEST_METRICS = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/test_evaluation/test_metrics.json"

N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 42


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(f"{o.__class__.__name__} not serializable")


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


def stratified_bootstrap_ci(y_true, y_prob, n_boot, seed):
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y_true == 1)[0]
    neg_idx = np.where(y_true == 0)[0]
    roc_s, pr_s = np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        idx = np.concatenate([rng.choice(pos_idx, len(pos_idx), replace=True),
                               rng.choice(neg_idx, len(neg_idx), replace=True)])
        roc_s[i] = roc_auc_score(y_true[idx], y_prob[idx])
        pr_s[i] = average_precision_score(y_true[idx], y_prob[idx])
    ci = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
    return {"roc_auc": {"mean": float(roc_s.mean()), "ci95": ci(roc_s)},
            "pr_auc": {"mean": float(pr_s.mean()), "ci95": ci(pr_s)}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], required=True,
                         help="'val' = internal dry-run only (validates this script). 'test' = the one official evaluation.")
    args = parser.parse_args()

    is_dry_run = args.split == "val"
    out_dir = OUT_DIR if not is_dry_run else (OUT_DIR / "_dry_run_val_check")
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---- Step 1: checkpoint MD5 verification ----
    ckpt_md5 = md5_of(SELECTED_CKPT)
    if ckpt_md5 != EXPECTED_CKPT_MD5:
        print(f"STOPPED: checkpoint MD5 mismatch. Expected {EXPECTED_CKPT_MD5}, got {ckpt_md5}. "
              f"Refusing to evaluate.", file=sys.stderr)
        return 1
    logger.info("Step 1 PASSED: checkpoint MD5 verified (%s).", ckpt_md5)

    cfg = load_config("configs/hybrid_cnn_vit_v2.yaml")
    hcfg = cfg["hybrid_cnn_vit_v2_training"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    split_dir = resolve_path(hcfg["split_dir"])
    processed_dir = resolve_path(hcfg["processed_dir"])

    # ---- Step 3: re-verify split shape + leakage before touching any image ----
    if not is_dry_run:
        train_df = pd.read_csv(split_dir / "train.csv", dtype={"duplicate_group_id": str})
        val_df = pd.read_csv(split_dir / "val.csv", dtype={"duplicate_group_id": str})
        test_df = pd.read_csv(split_dir / "test.csv", dtype={"duplicate_group_id": str})
        n_total, n_pos, n_neg = len(test_df), int((test_df.binary_label == "positive").sum()), int((test_df.binary_label == "negative").sum())
        if (n_total, n_pos, n_neg) != (EXPECTED_TEST["total"], EXPECTED_TEST["positive"], EXPECTED_TEST["negative"]):
            print(f"STOPPED: test.csv shape mismatch: got total={n_total} pos={n_pos} neg={n_neg}, "
                  f"expected {EXPECTED_TEST}. Refusing to evaluate.", file=sys.stderr)
            return 1
        for col in ("filename", "md5_hash", "duplicate_group_id"):
            tv = set(train_df[col]) & set(val_df[col])
            tt = set(train_df[col]) & set(test_df[col])
            vt = set(val_df[col]) & set(test_df[col])
            if tv or tt or vt:
                print(f"STOPPED: leakage detected on '{col}'. Refusing to evaluate.", file=sys.stderr)
                return 1
        logger.info("Step 3 PASSED: test.csv shape (%d/%d/%d) and zero leakage re-confirmed.", n_total, n_pos, n_neg)
    else:
        logger.info("DRY RUN (--split val): skipping test-specific checks; validating script correctness only.")

    # ---- Step 2: load model + frozen config/threshold ----
    model = HybridCNNViTV2(
        img_size=hcfg["input_size"], cnn_base_channels=hcfg["cnn_base_channels"],
        vit_embed_dim=hcfg["vit_embed_dim"], vit_depth=hcfg["vit_depth"], vit_num_heads=hcfg["vit_num_heads"],
        vit_mlp_ratio=hcfg["vit_mlp_ratio"], vit_attn_dropout=hcfg["vit_attn_dropout"],
        vit_drop_path_rate=hcfg["vit_drop_path_rate"], head_hidden_dim=hcfg["head_hidden_dim"],
        head_dropout=hcfg["head_dropout"], initial_vit_gate=hcfg["initial_vit_gate"],
    ).to(device)
    ckpt = torch.load(SELECTED_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    logger.info("Step 2 PASSED: model loaded, frozen threshold = %.4f (fixed, not re-derived).", FROZEN_THRESHOLD)

    # ---- Step 4: evaluate (exactly once per split) ----
    ds = ActiveTBClassifierDataset(split_dir / f"{args.split}.csv", processed_dir, target_size=hcfg["input_size"],
                                    augment=False, normalize_mean=tuple(hcfg["normalize_mean"]),
                                    normalize_std=tuple(hcfg["normalize_std"]))
    loader = DataLoader(ds, batch_size=16, shuffle=False, drop_last=False)
    logger.info("Running inference on split=%s (n=%d) %s", args.split, len(ds),
                "[DRY RUN]" if is_dry_run else "[OFFICIAL, ONE-TIME]")
    y_true, y_prob = collect(model, loader, device)

    m = compute_metrics_at_threshold(y_true, y_prob, threshold=FROZEN_THRESHOLD)
    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob))

    metrics = {
        "split": args.split, "is_dry_run": is_dry_run,
        "checkpoint": str(SELECTED_CKPT.relative_to(PROJECT_ROOT)), "checkpoint_md5": ckpt_md5,
        "frozen_threshold": FROZEN_THRESHOLD,
        "n_total": int(len(y_true)), "n_positive": int(y_true.sum()), "n_negative": int((1 - y_true).sum()),
        "pr_auc": pr_auc, "roc_auc": roc_auc,
        "accuracy": m.accuracy, "precision": m.precision, "recall_sensitivity": m.recall,
        "specificity": m.specificity, "f1": m.f1,
        "confusion_matrix": {"tp": m.tp, "tn": m.tn, "fp": m.fp, "fn": m.fn},
    }
    if not is_dry_run:
        metrics["bootstrap_95ci"] = {"method": f"stratified bootstrap n={N_BOOTSTRAP} seed={BOOTSTRAP_SEED}",
                                      **stratified_bootstrap_ci(y_true, y_prob, N_BOOTSTRAP, BOOTSTRAP_SEED)}

    (out_dir / f"{args.split}_metrics.json").write_text(json.dumps(metrics, indent=2, default=_json_default))

    pred_df = pd.read_csv(split_dir / f"{args.split}.csv").reset_index(drop=True)
    pred_df["true_label"] = y_true.astype(int)
    pred_df["predicted_probability"] = y_prob
    pred_df["predicted_label_at_0.5"] = (y_prob >= FROZEN_THRESHOLD).astype(int)
    pred_df.to_csv(out_dir / f"{args.split}_predictions.csv", index=False)

    print(f"\n=== {'DRY RUN (val)' if is_dry_run else 'OFFICIAL TEST EVALUATION'} — split={args.split} ===")
    print(f"n={len(y_true)} (pos={int(y_true.sum())}, neg={int((1-y_true).sum())})")
    print(f"PR-AUC={pr_auc:.4f}  ROC-AUC={roc_auc:.4f}  Accuracy={m.accuracy:.4f}  "
          f"Precision={m.precision:.4f}  Recall={m.recall:.4f}  Specificity={m.specificity:.4f}  F1={m.f1:.4f}")
    print(f"Confusion matrix: TP={m.tp} TN={m.tn} FP={m.fp} FN={m.fn}")
    print(f"Outputs written to {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
