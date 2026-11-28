#!/usr/bin/env python3
"""
A NEW, SEPARATE training run of Hybrid CNN-ViT V2 whose sole purpose is
to produce a trailing window of late-epoch checkpoints for a genuine
multi-checkpoint SWA experiment (the original training run only ever
persisted 2 checkpoints -- best + last -- which is why the prior
experiment could only do a degenerate 2-point average).

Mirrors scripts/train_classifier_v2.py's safety structure exactly:
  - test.csv is NEVER read anywhere in this file.
  - pos_weight is computed from the TRAIN dataset object only.
  - --full-training-approved is required, same gate as the original script.
  - Uses the SAME split manifests, SAME model architecture, and (unless
    explicitly overridden on the command line) the SAME hyperparameters
    as the original V2 training config -- "existing training
    configuration initially unchanged" per instruction.

Differs from scripts/train_classifier_v2.py ONLY in:
  - A distinct checkpoint_dir / experiment_name / log_root, so the
    ORIGINAL hybrid_v2_best.pt / hybrid_v2_last.pt and the original
    experiment's logs are never touched, read, or overwritten by this run.
  - Passes trailing_checkpoint_window=N to HybridV2Trainer so a trailing
    window of per-epoch checkpoints is retained (see
    src/training/classifier_trainer_v2.py's additive, default-off
    `trailing_checkpoint_window` parameter).

Usage:
    python scripts/train_classifier_v2_swa_experiment.py \
        --mode full --full-training-approved --trailing-window 12
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.hybrid_cnn_vit_v2 import HybridCNNViTV2, count_trainable_parameters  # noqa: E402
from src.training.classifier_dataset import ActiveTBClassifierDataset  # noqa: E402
from src.training.classifier_trainer_v2 import HybridV2Trainer, TrainingHaltedSafely  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402
from src.utils.reproducibility import set_seed  # noqa: E402

logger = get_logger("train_classifier_v2_swa_experiment")

EXPERIMENT_NAME = "hybrid_v2_swa_run"
CHECKPOINT_DIR = PROJECT_ROOT / "outputs/checkpoints/classifier_v2_experiments/swa_multipoint_training" / EXPERIMENT_NAME
LOG_ROOT = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/optimization_experiments/experiment4_multipoint_swa/training_run"


def build_model(hcfg: dict) -> HybridCNNViTV2:
    return HybridCNNViTV2(
        img_size=hcfg["input_size"], cnn_base_channels=hcfg["cnn_base_channels"],
        vit_embed_dim=hcfg["vit_embed_dim"], vit_depth=hcfg["vit_depth"], vit_num_heads=hcfg["vit_num_heads"],
        vit_mlp_ratio=hcfg["vit_mlp_ratio"], vit_attn_dropout=hcfg["vit_attn_dropout"],
        vit_drop_path_rate=hcfg["vit_drop_path_rate"], head_hidden_dim=hcfg["head_hidden_dim"],
        head_dropout=hcfg["head_dropout"], initial_vit_gate=hcfg["initial_vit_gate"],
    )


def build_datasets(hcfg: dict):
    split_dir = resolve_path(hcfg["split_dir"])
    processed_dir = resolve_path(hcfg["processed_dir"])
    train_manifest = split_dir / "train.csv"
    val_manifest = split_dir / "val.csv"
    # Deliberately: no reference to `split_dir / "test.csv"` anywhere in this script.

    train_ds = ActiveTBClassifierDataset(
        train_manifest, processed_dir, target_size=hcfg["input_size"], augment=True,
        normalize_mean=tuple(hcfg["normalize_mean"]), normalize_std=tuple(hcfg["normalize_std"]),
    )
    val_ds = ActiveTBClassifierDataset(
        val_manifest, processed_dir, target_size=hcfg["input_size"], augment=False,
        normalize_mean=tuple(hcfg["normalize_mean"]), normalize_std=tuple(hcfg["normalize_std"]),
    )
    return train_ds, val_ds


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/hybrid_cnn_vit_v2.yaml")
    parser.add_argument("--mode", choices=["pilot", "full"], required=True)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--trailing-window", type=int, default=12,
                         help="Number of trailing per-epoch checkpoints to retain for SWA.")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--full-training-approved", action="store_true",
                         help="Required together with --mode full. Must only be passed after explicit "
                              "user approval was already given in this project's conversation history.")
    args = parser.parse_args()

    if args.mode == "full" and not args.full_training_approved:
        logger.error("REFUSING: --mode full requires --full-training-approved. Only --mode pilot may be run "
                      "otherwise, until explicit approval is given to launch this new training run.")
        return 1

    cfg = load_config(args.config)
    hcfg = cfg["hybrid_cnn_vit_v2_training"]
    seed = hcfg.get("seed", cfg["project"]["seed"])
    set_seed(seed, deterministic=False)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    batch_size = args.batch_size or hcfg["batch_size"]
    total_epochs = args.epochs or (3 if args.mode == "pilot" else hcfg["full_training_epochs"])
    patience = args.patience or (total_epochs if args.mode == "pilot" else hcfg["early_stopping_patience"])

    logger.info("=== NEW multi-checkpoint-SWA training run: mode=%s, device=%s, batch_size=%d, "
                "total_epochs=%d, patience=%d, trailing_window=%d ===",
                args.mode, device, batch_size, total_epochs, patience, args.trailing_window)
    logger.info("Checkpoint dir (SEPARATE from the original run): %s", CHECKPOINT_DIR)
    logger.info("This run uses the SAME hyperparameters as hybrid_cnn_vit_v2_training in configs/config.yaml, "
                 "UNCHANGED, except for checkpoint retention policy (this script's own addition).")

    train_ds, val_ds = build_datasets(hcfg)
    pos_weight = train_ds.negative_count() / train_ds.positive_count()
    logger.info("Train set: %d images (positive=%d, negative=%d). pos_weight=%.4f (computed from TRAIN only).",
                len(train_ds), train_ds.positive_count(), train_ds.negative_count(), pos_weight)
    logger.info("Val set: %d images (positive=%d, negative=%d).", len(val_ds),
                val_ds.positive_count(), val_ds.negative_count())
    logger.info("test.csv is NOT loaded by this script at any point.")

    model = build_model(hcfg)
    n_params = count_trainable_parameters(model)
    logger.info("[%s] trainable parameters: %s", EXPERIMENT_NAME, f"{n_params:,}")

    trainer = HybridV2Trainer(
        model=model, device=device, pos_weight=pos_weight,
        cnn_lr=hcfg["cnn_lr"], cnn_weight_decay=hcfg["cnn_weight_decay"],
        vit_lr=hcfg["vit_lr"], vit_weight_decay=hcfg["vit_weight_decay"],
        other_lr=hcfg["other_lr"], other_weight_decay=hcfg["other_weight_decay"],
        aux_loss_weight=hcfg["aux_loss_weight"], warmup_epochs=hcfg["warmup_epochs"],
        total_epochs=total_epochs, checkpoint_dir=CHECKPOINT_DIR, experiment_name=EXPERIMENT_NAME,
        early_stopping_patience=patience, min_available_memory_mb=hcfg["min_available_memory_mb"],
        trailing_checkpoint_window=args.trailing_window,
    )

    start_epoch = 0
    last_ckpt = CHECKPOINT_DIR / f"{EXPERIMENT_NAME}_last.pt"
    if args.resume and last_ckpt.is_file():
        resumed_epoch = trainer.load_checkpoint_for_resume(last_ckpt)
        start_epoch = resumed_epoch + 1
        if start_epoch >= total_epochs:
            logger.info("Already completed %d/%d epochs — skipping.", start_epoch, total_epochs)
            return 0

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)

    try:
        trainer.fit(train_loader, val_loader, start_epoch=start_epoch)
        halted = False
    except TrainingHaltedSafely as exc:
        logger.error("Halted safely: %s", exc)
        halted = True

    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = LOG_ROOT / f"orchestration_summary_{args.mode}.json"
    summary_path.write_text(json.dumps({
        "mode": args.mode, "device": device, "batch_size": batch_size, "total_epochs": total_epochs,
        "patience": patience, "pos_weight": pos_weight, "n_params": n_params,
        "trailing_window": args.trailing_window,
        "best_epoch": trainer.best_epoch, "best_val_pr_auc": trainer.best_val_pr_auc,
        "epochs_run": len(trainer.history), "halted": halted,
        "checkpoint_dir": str(CHECKPOINT_DIR),
    }, indent=2))
    logger.info("Wrote orchestration summary -> %s", summary_path)
    return 0 if not halted else 1


if __name__ == "__main__":
    sys.exit(main())
