#!/usr/bin/env python3
"""
Train ONE fold of the 5-fold cross-validation, reusing the existing,
UNMODIFIED Hybrid V2 model/trainer/dataset classes
(src/models/hybrid_cnn_vit_v2.py, src/training/classifier_trainer_v2.py,
src/training/classifier_dataset.py) -- no architecture, loss, optimizer,
scheduler, or augmentation change of any kind.

A FRESH model is constructed for every fold (no weight transfer between
folds). pos_weight is computed from THAT FOLD's own training dataset only.
Checkpoints are written to a fold-specific directory, completely separate
from the original baseline checkpoint
(outputs/checkpoints/classifier_v2/hybrid_v2/), which this script never
reads, writes, or deletes.

Reads ONLY data/splits/tbx11k_binary_v1_cv5/fold{N}_train.csv and
fold{N}_val.csv (built by scripts/build_cv_folds.py from the original
5,664-image train partition). Never reads the original val.csv (1,652) or
test.csv (944).

Usage:
    python scripts/train_cv_fold.py --fold 0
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

logger = get_logger("train_cv_fold")

CV_SPLIT_DIR = PROJECT_ROOT / "data" / "splits" / "tbx11k_binary_v1_cv5"
CV_CHECKPOINT_ROOT = PROJECT_ROOT / "outputs" / "checkpoints" / "classifier_v2_cv"
CV_LOG_ROOT = PROJECT_ROOT / "experiments" / "hybrid_cnn_vit_v2_training" / "cross_validation"


def build_model(hcfg: dict) -> HybridCNNViTV2:
    """Identical to scripts/train_classifier_v2.py's build_model -- imported
    pattern reproduced here (not a modified copy) because that script's
    function is module-local, not exported; the construction call is
    byte-for-byte the same config keys."""
    return HybridCNNViTV2(
        img_size=hcfg["input_size"], cnn_base_channels=hcfg["cnn_base_channels"],
        vit_embed_dim=hcfg["vit_embed_dim"], vit_depth=hcfg["vit_depth"], vit_num_heads=hcfg["vit_num_heads"],
        vit_mlp_ratio=hcfg["vit_mlp_ratio"], vit_attn_dropout=hcfg["vit_attn_dropout"],
        vit_drop_path_rate=hcfg["vit_drop_path_rate"], head_hidden_dim=hcfg["head_hidden_dim"],
        head_dropout=hcfg["head_dropout"], initial_vit_gate=hcfg["initial_vit_gate"],
    )


def build_fold_datasets(hcfg: dict, fold: int):
    processed_dir = resolve_path(hcfg["processed_dir"])
    train_manifest = CV_SPLIT_DIR / f"fold{fold}_train.csv"
    val_manifest = CV_SPLIT_DIR / f"fold{fold}_val.csv"
    if not train_manifest.is_file() or not val_manifest.is_file():
        raise FileNotFoundError(f"Fold {fold} manifests not found under {CV_SPLIT_DIR}. "
                                 f"Run scripts/build_cv_folds.py first.")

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
    parser.add_argument("--fold", type=int, required=True, choices=[0, 1, 2, 3, 4])
    parser.add_argument("--config", default="configs/hybrid_cnn_vit_v2.yaml")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    hcfg = cfg["hybrid_cnn_vit_v2_training"]
    seed = hcfg.get("seed", cfg["project"]["seed"])
    # SAME seed as the baseline run for every fold (not varied per fold) -- this is the project's
    # configured reproducibility seed, not a CV-specific choice silently introduced.
    set_seed(seed, deterministic=False)

    device = "mps" if torch.backends.mps.is_available() else "cpu"
    batch_size = hcfg["batch_size"]
    total_epochs = hcfg["full_training_epochs"]
    patience = hcfg["early_stopping_patience"]
    # Epoch budget, patience, batch size, LR, architecture, loss, optimizer, scheduler and augmentation
    # are read UNCHANGED from the same config block the original baseline run used -- none are
    # overridden or varied per fold.

    logger.info("=== CV Fold %d training: device=%s, batch_size=%d, total_epochs=%d, patience=%d ===",
                args.fold, device, batch_size, total_epochs, patience)

    train_ds, val_ds = build_fold_datasets(hcfg, args.fold)
    pos_weight = train_ds.negative_count() / train_ds.positive_count()
    logger.info("Fold %d train set: %d images (positive=%d, negative=%d). pos_weight=%.4f "
                "(computed from THIS FOLD's training data only).",
                args.fold, len(train_ds), train_ds.positive_count(), train_ds.negative_count(), pos_weight)
    logger.info("Fold %d val set: %d images (positive=%d, negative=%d).", args.fold,
                len(val_ds), val_ds.positive_count(), val_ds.negative_count())
    logger.info("Original val.csv (1,652) and test.csv (944) are NOT loaded by this script at any point.")

    model = build_model(hcfg)  # FRESH model -- no weight transfer from any other fold or the baseline run
    n_params = count_trainable_parameters(model)
    logger.info("[fold %d] trainable parameters: %s", args.fold, f"{n_params:,}")

    checkpoint_dir = CV_CHECKPOINT_ROOT / f"fold{args.fold}" / "hybrid_v2"
    experiment_name = f"hybrid_v2_fold{args.fold}"

    trainer = HybridV2Trainer(
        model=model, device=device, pos_weight=pos_weight,
        cnn_lr=hcfg["cnn_lr"], cnn_weight_decay=hcfg["cnn_weight_decay"],
        vit_lr=hcfg["vit_lr"], vit_weight_decay=hcfg["vit_weight_decay"],
        other_lr=hcfg["other_lr"], other_weight_decay=hcfg["other_weight_decay"],
        aux_loss_weight=hcfg["aux_loss_weight"], warmup_epochs=hcfg["warmup_epochs"],
        total_epochs=total_epochs, checkpoint_dir=checkpoint_dir, experiment_name=experiment_name,
        early_stopping_patience=patience, min_available_memory_mb=hcfg["min_available_memory_mb"],
    )
    # Model selection (best.pt) uses ONLY this fold's own validation PR-AUC, via the unmodified
    # HybridV2Trainer.fit() logic -- no cross-fold or test-set signal is ever involved.

    start_epoch = 0
    last_ckpt = checkpoint_dir / f"{experiment_name}_last.pt"
    if args.resume and last_ckpt.is_file():
        resumed_epoch = trainer.load_checkpoint_for_resume(last_ckpt)
        start_epoch = resumed_epoch + 1
        if start_epoch >= total_epochs:
            logger.info("Fold %d already completed %d/%d epochs — skipping.", args.fold, start_epoch, total_epochs)
            return 0

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=0)

    import time
    t_start = time.time()
    try:
        trainer.fit(train_loader, val_loader, start_epoch=start_epoch)
        halted = False
    except TrainingHaltedSafely as exc:
        logger.error("Fold %d halted safely: %s", args.fold, exc)
        halted = True
    elapsed_s = time.time() - t_start

    CV_LOG_ROOT.mkdir(parents=True, exist_ok=True)
    summary_path = CV_LOG_ROOT / f"fold{args.fold}_training_summary.json"
    summary_path.write_text(json.dumps({
        "fold": args.fold, "device": device, "batch_size": batch_size, "total_epochs_budget": total_epochs,
        "patience": patience, "pos_weight": pos_weight, "n_params": n_params,
        "best_epoch": trainer.best_epoch, "best_val_pr_auc": trainer.best_val_pr_auc,
        "epochs_run": len(trainer.history), "halted": halted,
        "elapsed_seconds": elapsed_s, "elapsed_seconds_per_epoch": elapsed_s / max(1, len(trainer.history)),
        "train_manifest": str((CV_SPLIT_DIR / f"fold{args.fold}_train.csv").relative_to(PROJECT_ROOT)),
        "val_manifest": str((CV_SPLIT_DIR / f"fold{args.fold}_val.csv").relative_to(PROJECT_ROOT)),
        "checkpoint_dir": str(checkpoint_dir.relative_to(PROJECT_ROOT)),
    }, indent=2))
    logger.info("Fold %d: %d epochs in %.1fs (%.1fs/epoch). best_epoch=%d, best_val_pr_auc=%.4f. Summary -> %s",
                args.fold, len(trainer.history), elapsed_s, elapsed_s / max(1, len(trainer.history)),
                trainer.best_epoch, trainer.best_val_pr_auc, summary_path)
    return 0 if not halted else 1


if __name__ == "__main__":
    sys.exit(main())
