#!/usr/bin/env python3
"""
EXPERIMENT 2 — Stochastic Weight Averaging (SWA), VALIDATION ONLY.

Read-only with respect to the existing checkpoints: no gradient-based
weight update is ever performed. No training, no fine-tuning, no
architecture change, no overwrite of the original best/last checkpoints,
no test-label access anywhere in this file.

=============================================================================
STEP 1 — INSPECT LATE-EPOCH CHECKPOINTS (performed before anything else)
=============================================================================
outputs/checkpoints/classifier_v2/hybrid_v2/ contains exactly TWO weight
files: hybrid_v2_best.pt (epoch 45, 0-indexed -> human epoch 46) and
hybrid_v2_last.pt (epoch 57, 0-indexed -> human epoch 58).

Why only two: src/training/classifier_trainer_v2.py's `_save_checkpoint`
is called with tag="best" ONLY when val_pr_auc strictly improves, and
tag="last" EVERY epoch -- but "last" always writes to the SAME filename
(hybrid_v2_{experiment_name}_last.pt), overwriting the previous epoch's
"last" checkpoint. No per-epoch snapshot (epoch 46, 47, ..., 56) was ever
separately persisted during this training run.

CONSEQUENCE: classical SWA (averaging a trailing WINDOW of, typically,
5-10+ per-epoch checkpoints to smooth out end-of-training noise) is NOT
fully executable with the artifacts this run actually produced. Only a
degenerate, 2-point average (best@epoch46, last@epoch58 -- 12 epochs
apart, both within the final third of the 58-epoch run) is possible
without retraining. This script proceeds with that 2-point average,
explicitly labeled as such throughout -- not represented as full-window
SWA. This is flagged here as a known limitation for any future run that
wants to use proper multi-checkpoint SWA (it would need to persist a
trailing window of per-epoch checkpoints during training).

=============================================================================
STEP 2 — COMPATIBILITY CHECK
=============================================================================
Verified programmatically before averaging: both checkpoints' state_dicts
have identical key sets and identical tensor shapes (same architecture,
same config) -- see assertion below. If this ever fails, the script stops
rather than forcing an average of incompatible tensors.

=============================================================================
STEP 3 — BATCHNORM RECALIBRATION (standard SWA post-processing, NOT training)
=============================================================================
The CNN branch uses BatchNorm2d. Naively averaging two checkpoints'
BatchNorm running_mean/running_var is a known-poor approximation (these
are the first two moments of two different, non-identical data-pass
distributions -- their arithmetic mean is not the moment of any real
distribution). Standard SWA practice (Izmailov et al., 2018; the same
logic as `torch.optim.swa_utils.update_bn`) is: average all OTHER
parameters, then RESET BatchNorm running stats and recompute them via a
forward-only pass over data in train() mode, with NO gradient computation
and NO optimizer step anywhere -- only BatchNorm's own momentum-based
buffer update runs. This uses the TRAINING images (never test, never a
gradient) purely to re-estimate BatchNorm statistics for the new,
averaged weights -- this is the same thing BatchNorm always does and is
explicitly part of the SWA technique itself, not a training step.
"""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.classifier_metrics import compute_metrics_at_threshold  # noqa: E402
from src.models.hybrid_cnn_vit_v2 import HybridCNNViTV2  # noqa: E402
from src.training.classifier_dataset import ActiveTBClassifierDataset  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402

logger = get_logger("experiment2_swa_v2")
OUT_DIR = PROJECT_ROOT / "experiments" / "hybrid_cnn_vit_v2_training" / "optimization_experiments" / "experiment2_swa"
NEW_CKPT_DIR = PROJECT_ROOT / "outputs" / "checkpoints" / "classifier_v2_experiments" / "swa"
TEST_EVAL_META = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/test_evaluation/evaluation_metadata.json"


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


def build_model(hcfg: dict, device: str) -> HybridCNNViTV2:
    return HybridCNNViTV2(
        img_size=hcfg["input_size"], cnn_base_channels=hcfg["cnn_base_channels"],
        vit_embed_dim=hcfg["vit_embed_dim"], vit_depth=hcfg["vit_depth"], vit_num_heads=hcfg["vit_num_heads"],
        vit_mlp_ratio=hcfg["vit_mlp_ratio"], vit_attn_dropout=hcfg["vit_attn_dropout"],
        vit_drop_path_rate=hcfg["vit_drop_path_rate"], head_hidden_dim=hcfg["head_hidden_dim"],
        head_dropout=hcfg["head_dropout"], initial_vit_gate=hcfg["initial_vit_gate"],
    ).to(device)


@torch.no_grad()
def average_state_dicts(sd_a: dict, sd_b: dict) -> dict:
    assert set(sd_a.keys()) == set(sd_b.keys()), "state_dict key mismatch -- refusing to average incompatible checkpoints"
    averaged = {}
    for k in sd_a:
        a, b = sd_a[k], sd_b[k]
        assert a.shape == b.shape, f"shape mismatch at {k}: {a.shape} vs {b.shape}"
        if torch.is_floating_point(a):
            averaged[k] = (a.float() + b.float()) / 2.0
        else:
            averaged[k] = a.clone()  # integer buffers (e.g. num_batches_tracked) -- reset properly below anyway
    return averaged


@torch.no_grad()
def recalibrate_batchnorm(model: nn.Module, loader: DataLoader, device: str) -> None:
    """Standard SWA BatchNorm recalibration: reset running stats, use
    cumulative (not exponential) averaging during one forward-only pass
    over the given loader's images, then restore each module's original
    momentum. No gradient is computed anywhere in this function.

    model.eval() is used for every OTHER module (disabling dropout/
    drop-path deterministically) and only the BatchNorm2d submodules are
    individually flipped back to training=True so they compute per-batch
    statistics. This both sidesteps a known MPS backend limitation
    (scaled_dot_product_attention does not support dropout under
    torch.no_grad() -- the same issue already documented and worked
    around in src/training/classifier_trainer_v2.py's own monitoring
    code) and is itself the more correct choice: a deterministic,
    dropout-free forward pass gives a cleaner BatchNorm statistic
    estimate than a dropout-noised one."""
    bn_modules = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    if not bn_modules:
        return
    original_momenta = {m: m.momentum for m in bn_modules}

    model.eval()  # disables all dropout/drop-path; BN modules also become eval here, re-enabled individually below
    for m in bn_modules:
        m.training = True
        m.reset_running_stats()
        m.momentum = None  # None -> cumulative moving average instead of exponential

    for batch in loader:
        images = batch["image"].to(device)
        model(images, return_extras=False)

    for m in bn_modules:
        m.momentum = original_momenta[m]
        m.training = False
    model.eval()


def metrics_block(y_true, y_prob, thresholds):
    out = {"roc_auc": float(roc_auc_score(y_true, y_prob)), "pr_auc": float(average_precision_score(y_true, y_prob))}
    for name, thr in thresholds.items():
        m = compute_metrics_at_threshold(y_true, y_prob, threshold=thr)
        out[name] = {"threshold": thr, "precision": m.precision, "recall": m.recall,
                     "specificity": m.specificity, "f1": m.f1, "accuracy": m.accuracy,
                     "n_fn": m.fn, "n_fp": m.fp, "tn": m.tn, "tp": m.tp}
    return out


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
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/hybrid_cnn_vit_v2.yaml")
    hcfg = cfg["hybrid_cnn_vit_v2_training"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    ckpt_dir = resolve_path(hcfg["checkpoint_root"]) / "hybrid_v2"
    best_path, last_path = ckpt_dir / "hybrid_v2_best.pt", ckpt_dir / "hybrid_v2_last.pt"
    available_ckpts = sorted(p.name for p in ckpt_dir.glob("*.pt"))
    logger.info("STEP 1 — checkpoints found in %s: %s", ckpt_dir, available_ckpts)

    best_md5, last_md5 = md5_of(best_path), md5_of(last_path)
    prior_meta = json.loads(TEST_EVAL_META.read_text())
    if best_md5 != prior_meta["checkpoint"]["md5"]:
        print(f"STOPPED: hybrid_v2_best.pt changed since prior evaluation. Refusing to proceed.", file=sys.stderr)
        return 1
    frozen_threshold = float(prior_meta["integrity_checks"]["4_threshold_frozen_before_test_access"]
                              ["frozen_recall_prioritized_threshold"])
    thresholds = {"default_0.5": 0.5, "frozen_val_selected": frozen_threshold}

    ckpt_best = torch.load(best_path, map_location=device, weights_only=False)
    ckpt_last = torch.load(last_path, map_location=device, weights_only=False)
    logger.info("STEP 2 — compatibility: best=epoch%d(human %d), last=epoch%d(human %d)",
                ckpt_best["epoch"], ckpt_best["epoch"] + 1, ckpt_last["epoch"], ckpt_last["epoch"] + 1)
    sd_best, sd_last = ckpt_best["model_state_dict"], ckpt_last["model_state_dict"]
    assert set(sd_best.keys()) == set(sd_last.keys()), "Checkpoints are NOT compatible (key mismatch) — stopping."
    for k in sd_best:
        assert sd_best[k].shape == sd_last[k].shape, f"Checkpoints NOT compatible at {k} — stopping."
    logger.info("Compatibility confirmed: identical state_dict keys and shapes for both checkpoints.")

    swa_sd = average_state_dicts(sd_best, sd_last)

    split_dir = resolve_path(hcfg["split_dir"])
    processed_dir = resolve_path(hcfg["processed_dir"])
    train_ds = ActiveTBClassifierDataset(split_dir / "train.csv", processed_dir, target_size=hcfg["input_size"],
                                          augment=False, normalize_mean=tuple(hcfg["normalize_mean"]),
                                          normalize_std=tuple(hcfg["normalize_std"]))
    train_loader_for_bn = DataLoader(train_ds, batch_size=32, shuffle=False, drop_last=False)
    val_ds = ActiveTBClassifierDataset(split_dir / "val.csv", processed_dir, target_size=hcfg["input_size"],
                                        augment=False, normalize_mean=tuple(hcfg["normalize_mean"]),
                                        normalize_std=tuple(hcfg["normalize_std"]))
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, drop_last=False)

    swa_model = build_model(hcfg, device)
    swa_model.load_state_dict(swa_sd)
    logger.info("STEP 3 — recalibrating BatchNorm running stats via a forward-only pass over TRAIN images "
                "(n=%d; no gradient, no optimizer, no label use beyond dataloader plumbing).", len(train_ds))
    recalibrate_batchnorm(swa_model, train_loader_for_bn, device)

    # Evaluate: original best checkpoint, and SWA (averaged + BN-recalibrated), both on VAL only.
    orig_model = build_model(hcfg, device)
    orig_model.load_state_dict(sd_best)
    y_true_a, prob_orig = collect(orig_model, val_loader, device)
    y_true_b, prob_swa = collect(swa_model, val_loader, device)
    assert np.array_equal(y_true_a, y_true_b)
    y_true = y_true_a

    # Save the SWA checkpoint to a NEW location -- never touches the original checkpoint directory.
    NEW_CKPT_DIR.mkdir(parents=True, exist_ok=True)
    swa_ckpt_path = NEW_CKPT_DIR / "hybrid_v2_swa_2point_best_last.pt"
    torch.save({
        "swa_method": "2-point average (best@epoch46 + last@epoch58), BN-recalibrated on train images",
        "source_checkpoints": {"best": str(best_path), "last": str(last_path),
                                "best_md5": best_md5, "last_md5": last_md5},
        "model_state_dict": swa_model.state_dict(),
    }, swa_ckpt_path)
    logger.info("Saved SWA checkpoint to NEW path (original checkpoints untouched): %s", swa_ckpt_path)

    results = {
        "limitation": "Only 2 checkpoints exist for this run (best@epoch46, last@epoch58) — the trainer "
                       "overwrites 'last' every epoch and never persisted a trailing per-epoch window. "
                       "This is a 2-POINT average, NOT full-window SWA. See module docstring.",
        "checkpoints_used": {"best": {"path": str(best_path.relative_to(PROJECT_ROOT)), "epoch_human": ckpt_best["epoch"] + 1, "md5": best_md5},
                              "last": {"path": str(last_path.relative_to(PROJECT_ROOT)), "epoch_human": ckpt_last["epoch"] + 1, "md5": last_md5}},
        "bn_recalibration": {"performed": True, "data_used": "train.csv images only (no labels used for anything but dataloader), no gradient, no optimizer step",
                              "n_images": len(train_ds)},
        "swa_checkpoint_saved_to": str(swa_ckpt_path.relative_to(PROJECT_ROOT)),
        "n_val": int(len(y_true)), "n_positive": int(y_true.sum()), "n_negative": int((1 - y_true).sum()),
        "thresholds_used": thresholds,
        "original_best_checkpoint": metrics_block(y_true, prob_orig, thresholds),
        "swa_2point": metrics_block(y_true, prob_swa, thresholds),
        "deltas_swa_minus_original": {
            "delta_pr_auc": float(average_precision_score(y_true, prob_swa) - average_precision_score(y_true, prob_orig)),
            "delta_roc_auc": float(roc_auc_score(y_true, prob_swa) - roc_auc_score(y_true, prob_orig)),
        },
    }
    (OUT_DIR / "experiment2_swa_metrics.json").write_text(json.dumps(results, indent=2, default=_json_default))

    import pandas as pd
    val_df = pd.read_csv(split_dir / "val.csv").reset_index(drop=True)
    val_df["true_label"] = y_true.astype(int)
    val_df["prob_original_best"] = prob_orig
    val_df["prob_swa_2point"] = prob_swa
    val_df.to_csv(OUT_DIR / "experiment2_swa_val_predictions.csv", index=False)

    print(f"\n=== Experiment 2: SWA (2-point: best@46 + last@58) — VALIDATION ONLY ===")
    print(f"Original: PR-AUC={results['original_best_checkpoint']['pr_auc']:.4f}  ROC-AUC={results['original_best_checkpoint']['roc_auc']:.4f}")
    print(f"SWA     : PR-AUC={results['swa_2point']['pr_auc']:.4f}  ROC-AUC={results['swa_2point']['roc_auc']:.4f}")
    print(f"Outputs written to {OUT_DIR}")
    print(f"SWA checkpoint (new path, originals untouched): {swa_ckpt_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
