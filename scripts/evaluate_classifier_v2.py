#!/usr/bin/env python3
"""
Evaluation code for the Hybrid CNN-ViT V2 model (Prompt 23) - mirrors
scripts/evaluate_classifier.py's structure and the same test-set refusal
guard, adapted for HybridCNNViTV2's checkpoint format and main-head-only
inference path.

Usage:
    python scripts/evaluate_classifier_v2.py --checkpoint best --split val
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.classifier_metrics import full_report  # noqa: E402
from src.models.hybrid_cnn_vit_v2 import HybridCNNViTV2  # noqa: E402
from src.training.classifier_dataset import ActiveTBClassifierDataset  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402

logger = get_logger("evaluate_classifier_v2")


@torch.no_grad()
def collect_predictions(model, loader, device):
    model.eval()
    all_probs, all_labels = [], []
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"]
        logits = model(images, return_extras=False)
        all_probs.append(torch.sigmoid(logits).cpu().numpy())
        all_labels.append(labels.numpy())
    return np.concatenate(all_labels), np.concatenate(all_probs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/hybrid_cnn_vit_v2.yaml")
    parser.add_argument("--checkpoint", default="best", choices=["best", "last"])
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()

    if args.split == "test" and not args.allow_test:
        logger.error("REFUSING: evaluating the TEST split requires --allow-test. Use --split val for now.")
        return 1

    cfg = load_config(args.config)
    hcfg = cfg["hybrid_cnn_vit_v2_training"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    split_dir = resolve_path(hcfg["split_dir"])
    processed_dir = resolve_path(hcfg["processed_dir"])
    manifest = split_dir / f"{args.split}.csv"

    dataset = ActiveTBClassifierDataset(manifest, processed_dir, target_size=hcfg["input_size"], augment=False,
                                         normalize_mean=tuple(hcfg["normalize_mean"]),
                                         normalize_std=tuple(hcfg["normalize_std"]))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False)
    logger.info("Evaluating hybrid_v2 checkpoint=%s split=%s (%d images, positive=%d, negative=%d)",
                args.checkpoint, args.split, len(dataset), dataset.positive_count(), dataset.negative_count())

    model = HybridCNNViTV2(
        img_size=hcfg["input_size"], cnn_base_channels=hcfg["cnn_base_channels"],
        vit_embed_dim=hcfg["vit_embed_dim"], vit_depth=hcfg["vit_depth"], vit_num_heads=hcfg["vit_num_heads"],
        vit_mlp_ratio=hcfg["vit_mlp_ratio"], vit_attn_dropout=hcfg["vit_attn_dropout"],
        vit_drop_path_rate=hcfg["vit_drop_path_rate"], head_hidden_dim=hcfg["head_hidden_dim"],
        head_dropout=hcfg["head_dropout"], initial_vit_gate=hcfg["initial_vit_gate"],
    ).to(device)
    ckpt_path = resolve_path(hcfg["checkpoint_root"]) / "hybrid_v2" / f"hybrid_v2_{args.checkpoint}.pt"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    logger.info("Loaded checkpoint from epoch %d (best_val_pr_auc=%.4f at save time).",
                ckpt["epoch"], ckpt.get("best_val_pr_auc", float("nan")))

    y_true, y_prob = collect_predictions(model, loader, device)
    report = full_report(y_true, y_prob, recall_target=0.90)

    print(f"\n=== Evaluation: hybrid_v2 checkpoint={args.checkpoint} split={args.split} ===")
    for label, m in report.items():
        print(f"\n-- {label} (threshold={m.threshold:.3f}) --")
        print(f"  accuracy={m.accuracy:.4f}  precision={m.precision:.4f}  recall(sensitivity)={m.recall:.4f}  "
              f"specificity={m.specificity:.4f}  f1={m.f1:.4f}")
        print(f"  roc_auc={m.roc_auc:.4f}  pr_auc={m.pr_auc:.4f}")
        print(f"  confusion_matrix: TN={m.tn} FP={m.fp} FN={m.fn} TP={m.tp}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
