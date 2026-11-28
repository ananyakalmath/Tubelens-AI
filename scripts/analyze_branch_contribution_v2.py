#!/usr/bin/env python3
"""
POST-HOC branch contribution and representation analysis for the frozen
Hybrid CNN-ViT V2 Epoch 46 checkpoint. Read-only: no training, no
fine-tuning, no checkpoint or architecture modification, no threshold
tuning. Reuses the exact threshold already frozen (from validation
predictions only) during the prior, separate test-set evaluation — it is
READ from experiments/hybrid_cnn_vit_v2_training/test_evaluation/ and
never recomputed or altered, and that directory is never written to.

=============================================================================
DATA ACCESS DECLARATION (per instruction: document before loading)
=============================================================================
This script loads:
  (a) data/splits/.../val.csv images+labels — to compute branch-ablation
      metrics and gate statistics using the SAME methodology the training
      loop itself used for live per-epoch monitoring
      (src/training/classifier_trainer_v2.py::_forward_internals /
      _run_epoch_eval) — a cross-check against the training history, not
      a new decision.
  (b) data/splits/.../test.csv images+labels — used ONLY to extend the
      same descriptive, read-only representation analysis (branch
      agreement, gate distribution, ablation deltas) to the already
      -evaluated held-out set, for reporting/understanding purposes.
      No threshold, architecture, hyperparameter, or checkpoint-selection
      decision is made using test labels anywhere in this script. The
      test PR-AUC/ROC-AUC figures from the prior official evaluation are
      not recomputed here and are reported only as already-published
      reference numbers.
=============================================================================

Four forward-pass variants are computed per image, by calling the model's
already-approved submodules directly (same technique the trainer already
uses for monitoring) — the architecture itself is never changed:
  1. main         : full fused forward (cnn_norm, gate*vit_norm) -> head
  2. zero_vit     : (cnn_norm, 0) -> head                 [== "CNN-only" ablation]
  3. zero_cnn     : (0, gate*vit_norm) -> head             [new: ViT-through-gate-only ablation]
  4. vit_aux_head : aux_vit_head(vit_norm)                 [separate linear probe, UNDILUTED by gate, trained only via the auxiliary loss]

IMPORTANT: (3) and (4) are NOT the same thing, and this script keeps them
separate throughout — (4) bypasses the gate and the shared head entirely.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.classifier_metrics import compute_metrics_at_threshold  # noqa: E402
from src.models.hybrid_cnn_vit_v2 import HybridCNNViTV2  # noqa: E402
from src.training.classifier_dataset import ActiveTBClassifierDataset  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402

logger = get_logger("analyze_branch_contribution_v2")

TEST_EVAL_DIR = PROJECT_ROOT / "experiments" / "hybrid_cnn_vit_v2_training" / "test_evaluation"
OUT_DIR = PROJECT_ROOT / "experiments" / "hybrid_cnn_vit_v2_training" / "branch_contribution_analysis"

# Genuine, independently-trained V1 baselines (separate architectures,
# separate training runs) — NOT ablations of this checkpoint. Reused
# verbatim from the already-published V1/V2 comparison report for contrast.
V1_INDEPENDENT_BASELINES_VAL_PR_AUC = {
    "cnn_only_v1_independently_trained": 0.9613,
    "vit_only_v1_independently_trained": 0.8732,
}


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
    raise TypeError(f"Object of type {o.__class__.__name__} is not JSON serializable")


def dump_json(path: Path, obj: dict) -> None:
    path.write_text(json.dumps(obj, indent=2, default=_json_default))


@torch.no_grad()
def forward_internals_batch(model, images):
    """Mirrors classifier_trainer_v2.py's `_forward_internals`, PLUS a new
    `zero_cnn` variant. Calls existing submodules only — no architecture
    change. Model is already in eval() mode by the caller."""
    cnn_feat = model.cnn_branch(images)
    vit_feat = model.vit_branch(images)
    fused, gate, vit_norm_feat = model.fusion(cnn_feat, vit_feat)
    cnn_norm_feat = model.fusion.cnn_norm(cnn_feat)
    gated_vit = vit_norm_feat * gate.unsqueeze(-1)

    main_logits = model.head(fused)
    aux_logits = model.aux_vit_head(vit_norm_feat).squeeze(-1)

    zero_vit_logits = model.head(torch.cat([cnn_norm_feat, torch.zeros_like(gated_vit)], dim=1))
    zero_cnn_logits = model.head(torch.cat([torch.zeros_like(cnn_norm_feat), gated_vit], dim=1))

    return {
        "main_logits": main_logits, "aux_logits": aux_logits,
        "zero_vit_logits": zero_vit_logits, "zero_cnn_logits": zero_cnn_logits,
        "gate": gate, "cnn_norm_feat": cnn_norm_feat, "gated_vit": gated_vit,
    }


@torch.no_grad()
def run_split(model, loader, device) -> dict:
    model.eval()
    buf = {k: [] for k in ("labels", "main_prob", "aux_prob", "zero_vit_prob", "zero_cnn_prob",
                            "gate", "cnn_norm_energy", "gated_vit_energy")}
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].numpy()
        internals = forward_internals_batch(model, images)
        buf["labels"].append(labels)
        buf["main_prob"].append(torch.sigmoid(internals["main_logits"]).cpu().numpy())
        buf["aux_prob"].append(torch.sigmoid(internals["aux_logits"]).cpu().numpy())
        buf["zero_vit_prob"].append(torch.sigmoid(internals["zero_vit_logits"]).cpu().numpy())
        buf["zero_cnn_prob"].append(torch.sigmoid(internals["zero_cnn_logits"]).cpu().numpy())
        buf["gate"].append(internals["gate"].cpu().numpy())
        buf["cnn_norm_energy"].append(internals["cnn_norm_feat"].norm(dim=1).cpu().numpy())
        buf["gated_vit_energy"].append(internals["gated_vit"].norm(dim=1).cpu().numpy())
    return {k: np.concatenate(v) for k, v in buf.items()}


def branch_metrics_table(y_true: np.ndarray, probs_by_name: dict, thresholds: dict) -> dict:
    out = {}
    for name, probs in probs_by_name.items():
        out[name] = {}
        for thr_name, thr_val in thresholds.items():
            m = compute_metrics_at_threshold(y_true, probs, threshold=thr_val)
            out[name][thr_name] = {
                "threshold": thr_val, "accuracy": m.accuracy, "precision": m.precision,
                "recall": m.recall, "specificity": m.specificity, "f1": m.f1,
                "tn": m.tn, "fp": m.fp, "fn": m.fn, "tp": m.tp,
            }
        out[name]["roc_auc"] = roc_auc_score(y_true, probs) if len(np.unique(y_true)) > 1 else float("nan")
        out[name]["pr_auc"] = average_precision_score(y_true, probs) if len(np.unique(y_true)) > 1 else float("nan")
    return out


def pairwise_corr(a: np.ndarray, b: np.ndarray) -> float:
    return float(pearsonr(a, b)[0])


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    cfg = load_config("configs/hybrid_cnn_vit_v2.yaml")
    hcfg = cfg["hybrid_cnn_vit_v2_training"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    # ---- Re-confirm checkpoint identity/checksum against the PRIOR, UNTOUCHED test evaluation record
    prior_meta = json.loads((TEST_EVAL_DIR / "evaluation_metadata.json").read_text())
    checkpoint_root = resolve_path(hcfg["checkpoint_root"])
    ckpt_path = checkpoint_root / "hybrid_v2" / "hybrid_v2_best.pt"
    ckpt_md5 = md5_of(ckpt_path)
    if ckpt_md5 != prior_meta["checkpoint"]["md5"]:
        print(f"STOPPED: checkpoint md5 changed since prior test evaluation "
              f"({ckpt_md5} != {prior_meta['checkpoint']['md5']}). Refusing to proceed.", file=sys.stderr)
        return 1
    frozen_threshold = float(prior_meta["integrity_checks"]["4_threshold_frozen_before_test_access"]
                              ["frozen_recall_prioritized_threshold"])
    logger.info("Checkpoint identity confirmed unchanged (md5=%s). Reusing frozen threshold=%.6f "
                "read from the prior test-evaluation record (not recomputed).", ckpt_md5, frozen_threshold)

    split_dir = resolve_path(hcfg["split_dir"])
    processed_dir = resolve_path(hcfg["processed_dir"])

    model = HybridCNNViTV2(
        img_size=hcfg["input_size"], cnn_base_channels=hcfg["cnn_base_channels"],
        vit_embed_dim=hcfg["vit_embed_dim"], vit_depth=hcfg["vit_depth"], vit_num_heads=hcfg["vit_num_heads"],
        vit_mlp_ratio=hcfg["vit_mlp_ratio"], vit_attn_dropout=hcfg["vit_attn_dropout"],
        vit_drop_path_rate=hcfg["vit_drop_path_rate"], head_hidden_dim=hcfg["head_hidden_dim"],
        head_dropout=hcfg["head_dropout"], initial_vit_gate=hcfg["initial_vit_gate"],
    ).to(device)
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    logger.info("Loaded frozen checkpoint, epoch(0-indexed)=%d", ckpt["epoch"])

    thresholds = {"default_0.5": 0.5, "frozen_val_selected": frozen_threshold}

    results = {}
    for split_name, csv_name in (("val", "val.csv"), ("test", "test.csv")):
        ds = ActiveTBClassifierDataset(split_dir / csv_name, processed_dir, target_size=hcfg["input_size"],
                                        augment=False, normalize_mean=tuple(hcfg["normalize_mean"]),
                                        normalize_std=tuple(hcfg["normalize_std"]))
        loader = DataLoader(ds, batch_size=16, shuffle=False, drop_last=False)
        logger.info("Running branch-contribution forward passes on split=%s (n=%d)", split_name, len(ds))
        r = run_split(model, loader, device)
        results[split_name] = r

    out_metrics = {"thresholds_used": thresholds, "v1_independent_baselines_val_pr_auc": V1_INDEPENDENT_BASELINES_VAL_PR_AUC}

    for split_name, r in results.items():
        y_true = r["labels"].astype(int)
        probs_by_name = {
            "fused_main": r["main_prob"],
            "zero_vit_cnn_only_ablation": r["zero_vit_prob"],
            "zero_cnn_vit_through_gate_ablation": r["zero_cnn_prob"],
            "vit_aux_head_undiluted": r["aux_prob"],
        }
        split_block = {
            "n": int(len(y_true)), "n_positive": int(y_true.sum()), "n_negative": int((1 - y_true).sum()),
            "branch_metrics": branch_metrics_table(y_true, probs_by_name, thresholds),
            "gate": {
                "mean": float(r["gate"].mean()), "std": float(r["gate"].std()),
                "min": float(r["gate"].min()), "max": float(r["gate"].max()),
                "mean_given_positive": float(r["gate"][y_true == 1].mean()),
                "mean_given_negative": float(r["gate"][y_true == 0].mean()),
            },
            "feature_energy_share": {
                "mean_cnn_norm_energy": float(r["cnn_norm_energy"].mean()),
                "mean_gated_vit_energy": float(r["gated_vit_energy"].mean()),
                "mean_vit_share_of_total_energy": float(
                    (r["gated_vit_energy"] / (r["cnn_norm_energy"] + r["gated_vit_energy"])).mean()
                ),
            },
            "pairwise_probability_correlation": {
                "main_vs_zero_vit(cnn_only)": pairwise_corr(r["main_prob"], r["zero_vit_prob"]),
                "main_vs_zero_cnn": pairwise_corr(r["main_prob"], r["zero_cnn_prob"]),
                "main_vs_vit_aux_head": pairwise_corr(r["main_prob"], r["aux_prob"]),
                "zero_vit(cnn_only)_vs_vit_aux_head": pairwise_corr(r["zero_vit_prob"], r["aux_prob"]),
                "zero_vit(cnn_only)_vs_zero_cnn": pairwise_corr(r["zero_vit_prob"], r["zero_cnn_prob"]),
            },
        }
        # Prediction-flip analysis at the frozen threshold
        main_pred = (r["main_prob"] >= frozen_threshold).astype(int)
        flips = {}
        for name, probs in (("zero_vit(cnn_only)", r["zero_vit_prob"]), ("zero_cnn", r["zero_cnn_prob"]),
                             ("vit_aux_head", r["aux_prob"])):
            pred = (probs >= 0.5 if name == "vit_aux_head" else probs >= frozen_threshold).astype(int)
            # vit_aux_head compared at its OWN natural 0.5 (never calibrated against the fused threshold);
            # the two main-head ablations reuse the fused model's frozen threshold since they share its head.
            flips[name] = {
                "flip_rate": float((pred != main_pred).mean()),
                "mean_abs_prob_delta": float(np.abs(probs - r["main_prob"]).mean()),
            }
        split_block["prediction_change_vs_fused"] = flips
        out_metrics[split_name] = split_block

    dump_json(OUT_DIR / "branch_contribution_metrics.json", out_metrics)

    # ---------------------------------------------------------------- Plots
    r_test = results["test"]
    y_test = r_test["labels"].astype(int)

    # Gate distribution
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, split_name in zip(axes, ("val", "test")):
        g = results[split_name]["gate"]
        ax.hist(g, bins=40, color="tab:blue", alpha=0.8)
        ax.set_title(f"{split_name} gate distribution (mean={g.mean():.3f})", fontsize=9)
        ax.set_xlabel("gate value (ViT contribution weight)")
    fig.suptitle("Hybrid V2 (Epoch 46) — learned per-sample gate value distribution", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "gate_distribution.png", dpi=150)
    plt.close(fig)

    # Branch ablation PR-AUC / ROC-AUC comparison bar chart (test split)
    names = ["fused_main", "zero_vit_cnn_only_ablation", "zero_cnn_vit_through_gate_ablation", "vit_aux_head_undiluted"]
    labels_short = ["Fused\n(full model)", "Zero-ViT\n(CNN-only\nablation)", "Zero-CNN\n(ViT-through-\ngate ablation)", "ViT aux head\n(undiluted,\nnot in main path)"]
    pr_aucs = [out_metrics["test"]["branch_metrics"][n]["pr_auc"] for n in names]
    roc_aucs = [out_metrics["test"]["branch_metrics"][n]["roc_auc"] for n in names]
    x = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(8, 5))
    w = 0.35
    ax.bar(x - w / 2, pr_aucs, w, label="PR-AUC", color="tab:blue")
    ax.bar(x + w / 2, roc_aucs, w, label="ROC-AUC", color="tab:orange")
    ax.axhline(V1_INDEPENDENT_BASELINES_VAL_PR_AUC["cnn_only_v1_independently_trained"], color="gray",
               linestyle="--", linewidth=1, label="V1 independently-trained CNN-only (val PR-AUC, reference)")
    ax.axhline(V1_INDEPENDENT_BASELINES_VAL_PR_AUC["vit_only_v1_independently_trained"], color="gray",
               linestyle=":", linewidth=1, label="V1 independently-trained ViT-only (val PR-AUC, reference)")
    ax.set_xticks(x); ax.set_xticklabels(labels_short, fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("TEST split — fused vs. internal ablations (this checkpoint only)\nvs. genuinely independent V1 baselines (gray lines, VAL PR-AUC)", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "branch_ablation_metrics_comparison.png", dpi=150)
    plt.close(fig)

    # Probability agreement scatter matrix (test split)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    pairs = [("main_prob", "zero_vit_prob", "Fused vs Zero-ViT (CNN-only)"),
             ("main_prob", "zero_cnn_prob", "Fused vs Zero-CNN (ViT-through-gate)"),
             ("zero_vit_prob", "aux_prob", "Zero-ViT(CNN-only) vs ViT-aux-head")]
    for ax, (a, b, title) in zip(axes, pairs):
        colors = np.where(y_test == 1, "tab:red", "tab:gray")
        ax.scatter(r_test[a], r_test[b], c=colors, s=10, alpha=0.5)
        ax.plot([0, 1], [0, 1], color="black", linewidth=0.8, linestyle="--")
        corr = pairwise_corr(r_test[a], r_test[b])
        ax.set_title(f"{title}\nPearson r={corr:.3f}", fontsize=8.5)
        ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
        ax.set_xlabel(a); ax.set_ylabel(b)
    fig.suptitle("TEST split — predicted-probability agreement across pathways (red=TB-positive, gray=negative)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "branch_probability_agreement.png", dpi=150)
    plt.close(fig)

    # Feature energy share histogram (test split)
    share = r_test["gated_vit_energy"] / (r_test["cnn_norm_energy"] + r_test["gated_vit_energy"])
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.hist(share, bins=40, color="tab:green", alpha=0.8)
    ax.axvline(share.mean(), color="black", linestyle="--", label=f"mean={share.mean():.3f}")
    ax.set_xlabel("gated-ViT vector norm / (CNN-norm vector norm + gated-ViT vector norm)")
    ax.set_title("TEST split — per-sample share of the FUSED vector's energy\ncontributed by the (gated) ViT branch", fontsize=9)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "feature_contribution_share.png", dpi=150)
    plt.close(fig)

    print("\n=== Branch contribution analysis complete ===")
    print(f"Outputs written to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
