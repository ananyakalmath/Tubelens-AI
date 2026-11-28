#!/usr/bin/env python3
"""
Validation-only threshold sweep + temperature-scaling calibration analysis
for the SELECTED current-best model (Original Hybrid V2 + 2-checkpoint
SWA, val PR-AUC 0.9785). Read-only: no training, no checkpoint
modification, no architecture change. Test labels/predictions are NEVER
loaded anywhere in this file -- every step below operates on
data/splits/.../val.csv only.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.classifier_metrics import compute_metrics_at_threshold  # noqa: E402
from src.models.hybrid_cnn_vit_v2 import HybridCNNViTV2  # noqa: E402
from src.training.classifier_dataset import ActiveTBClassifierDataset  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402
from torch.utils.data import DataLoader

logger = get_logger("experiment5_threshold_calibration")
OUT_DIR = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/threshold_calibration_analysis"
SELECTED_CKPT = PROJECT_ROOT / "outputs/checkpoints/classifier_v2_experiments/swa/hybrid_v2_swa_2point_best_last.pt"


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
    logits_all, labels = [], []
    for batch in loader:
        images = batch["image"].to(device)
        logits = model(images, return_extras=False)
        logits_all.append(logits.cpu().numpy())
        labels.append(batch["label"].numpy())
    return np.concatenate(labels), np.concatenate(logits_all)


def metrics_at(y_true, y_prob, threshold):
    m = compute_metrics_at_threshold(y_true, y_prob, threshold=threshold)
    return {"threshold": float(threshold), "accuracy": m.accuracy, "precision": m.precision,
            "recall": m.recall, "specificity": m.specificity, "f1": m.f1,
            "tn": m.tn, "fp": m.fp, "fn": m.fn, "tp": m.tp}


def sweep_thresholds(y_true: np.ndarray, y_prob: np.ndarray) -> list[dict]:
    """Every distinct predicted probability is a candidate threshold --
    accuracy (and every other confusion-matrix-derived metric) is constant
    between consecutive sorted unique values, so checking exactly at each
    unique value is sufficient to find the true optimum, no grid
    approximation needed."""
    candidates = np.unique(y_prob)
    # also include 0.0 and 1.0+eps as boundary thresholds
    candidates = np.concatenate([[0.0], candidates, [1.0 + 1e-9]])
    return [metrics_at(y_true, y_prob, t) for t in candidates]


def best_accuracy_threshold(sweep: list[dict], min_recall: float = 0.0) -> dict:
    feasible = [r for r in sweep if r["recall"] >= min_recall]
    if not feasible:
        return None
    best_acc = max(r["accuracy"] for r in feasible)
    tied = [r for r in feasible if r["accuracy"] == best_acc]
    # tie-break: highest threshold among ties (most conservative / best precision for that accuracy)
    return max(tied, key=lambda r: r["threshold"])


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Standard temperature scaling (Guo et al. 2017): find scalar T>0
    minimizing PLAIN (unweighted) NLL of sigmoid(logit/T) against
    validation labels. Plain NLL, not pos_weight-reweighted, is the
    standard calibration-scaling objective (the goal is probability
    correctness, not re-deriving the training-time imbalance
    correction). This is a 1-parameter scalar fit on frozen, already
    -computed validation logits -- no network weights are touched, no
    gradient flows into the model."""
    logits_t = torch.tensor(logits, dtype=torch.float64)
    labels_t = torch.tensor(labels, dtype=torch.float64)

    def nll(log_t_scalar: float) -> float:
        t = float(np.exp(log_t_scalar))  # optimize in log-space to keep T>0 automatically
        scaled = logits_t / t
        loss = torch.nn.functional.binary_cross_entropy_with_logits(scaled, labels_t)
        return float(loss.item())

    res = minimize_scalar(nll, bounds=(np.log(0.05), np.log(20.0)), method="bounded")
    return float(np.exp(res.x))


def reliability_diagram(y_true, y_prob, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1])
    rows, ece = [], 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.sum() == 0:
            rows.append({"bin": b, "n": 0, "mean_pred": None, "empirical_rate": None})
            continue
        mp, er = float(y_prob[mask].mean()), float(y_true[mask].mean())
        rows.append({"bin": b, "n": int(mask.sum()), "mean_pred": mp, "empirical_rate": er})
        ece += (mask.sum() / len(y_true)) * abs(mp - er)
    return rows, float(ece)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/hybrid_cnn_vit_v2.yaml")
    hcfg = cfg["hybrid_cnn_vit_v2_training"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"

    model = HybridCNNViTV2(
        img_size=hcfg["input_size"], cnn_base_channels=hcfg["cnn_base_channels"],
        vit_embed_dim=hcfg["vit_embed_dim"], vit_depth=hcfg["vit_depth"], vit_num_heads=hcfg["vit_num_heads"],
        vit_mlp_ratio=hcfg["vit_mlp_ratio"], vit_attn_dropout=hcfg["vit_attn_dropout"],
        vit_drop_path_rate=hcfg["vit_drop_path_rate"], head_hidden_dim=hcfg["head_hidden_dim"],
        head_dropout=hcfg["head_dropout"], initial_vit_gate=hcfg["initial_vit_gate"],
    ).to(device)
    ckpt = torch.load(SELECTED_CKPT, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    logger.info("Loaded SELECTED checkpoint (Original + 2-point SWA): %s", SELECTED_CKPT)

    split_dir = resolve_path(hcfg["split_dir"])
    processed_dir = resolve_path(hcfg["processed_dir"])
    val_df = pd.read_csv(split_dir / "val.csv")
    val_ds = ActiveTBClassifierDataset(split_dir / "val.csv", processed_dir, target_size=hcfg["input_size"],
                                        augment=False, normalize_mean=tuple(hcfg["normalize_mean"]),
                                        normalize_std=tuple(hcfg["normalize_std"]))
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, drop_last=False)

    y_true, logits = collect(model, val_loader, device)
    y_prob = 1 / (1 + np.exp(-logits))  # sigmoid
    logger.info("Collected VAL predictions: n=%d (positive=%d, negative=%d). Test split never loaded.",
                len(y_true), int(y_true.sum()), int((1 - y_true).sum()))

    # ---------------------------------------------------------------- 1. Probability distribution
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.hist(y_prob[y_true == 0], bins=40, alpha=0.6, label=f"negative (n={int((y_true==0).sum())})", color="tab:gray")
    ax.hist(y_prob[y_true == 1], bins=40, alpha=0.6, label=f"positive (n={int((y_true==1).sum())})", color="tab:red")
    ax.axvline(0.5, color="black", linestyle="--", label="threshold=0.5")
    ax.set_yscale("log"); ax.set_xlabel("predicted probability"); ax.set_ylabel("count (log)")
    ax.set_title("SELECTED model (orig+2pt SWA) — VAL probability distribution")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "val_probability_distribution.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- 2-3. Threshold sweep
    sweep = sweep_thresholds(y_true, y_prob)
    overall_best_acc = best_accuracy_threshold(sweep, min_recall=0.0)
    recall_935 = best_accuracy_threshold(sweep, min_recall=0.935)
    recall_950 = best_accuracy_threshold(sweep, min_recall=0.950)
    baseline_05 = metrics_at(y_true, y_prob, 0.5)

    fig, ax1 = plt.subplots(figsize=(8, 5))
    thr = [r["threshold"] for r in sweep if 0 <= r["threshold"] <= 1]
    acc = [r["accuracy"] for r in sweep if 0 <= r["threshold"] <= 1]
    rec = [r["recall"] for r in sweep if 0 <= r["threshold"] <= 1]
    ax1.plot(thr, acc, label="accuracy", color="tab:blue")
    ax1.plot(thr, rec, label="recall", color="tab:red")
    for lbl, r, c in [("0.5 baseline", baseline_05, "black"), ("max-accuracy", overall_best_acc, "tab:green"),
                       ("recall>=93.5%", recall_935, "tab:orange"), ("recall>=95%", recall_950, "tab:purple")]:
        if r:
            ax1.axvline(r["threshold"], color=c, linestyle=":", linewidth=1, label=f"{lbl} (thr={r['threshold']:.3f})")
    ax1.axhline(0.935, color="orange", linestyle="--", linewidth=0.5)
    ax1.axhline(0.95, color="purple", linestyle="--", linewidth=0.5)
    ax1.set_xlabel("threshold"); ax1.set_ylabel("value"); ax1.set_ylim(0, 1.02)
    ax1.set_title("VAL — accuracy & recall vs. decision threshold")
    ax1.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "threshold_sweep_accuracy_recall.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- 5. Temperature scaling
    T = fit_temperature(logits, y_true)
    y_prob_calibrated = 1 / (1 + np.exp(-logits / T))
    brier_before = float(brier_score_loss(y_true, y_prob))
    brier_after = float(brier_score_loss(y_true, y_prob_calibrated))
    _, ece_before = reliability_diagram(y_true, y_prob, 10)
    _, ece_after = reliability_diagram(y_true, y_prob_calibrated, 10)
    pr_auc_before, pr_auc_after = average_precision_score(y_true, y_prob), average_precision_score(y_true, y_prob_calibrated)
    roc_auc_before, roc_auc_after = roc_auc_score(y_true, y_prob), roc_auc_score(y_true, y_prob_calibrated)

    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    for ax, probs, title in [(axes[0], y_prob, f"Before (T=1), ECE={ece_before:.4f}"),
                              (axes[1], y_prob_calibrated, f"After (T={T:.3f}), ECE={ece_after:.4f}")]:
        rel, _ = reliability_diagram(y_true, probs, 10)
        valid = [r for r in rel if r["n"] > 0]
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
        ax.plot([r["mean_pred"] for r in valid], [r["empirical_rate"] for r in valid], marker="o", color="tab:blue")
        ax.set_title(title, fontsize=9); ax.set_xlabel("mean predicted prob"); ax.set_ylabel("empirical rate")
    fig.suptitle("VAL reliability diagrams — temperature scaling", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "temperature_scaling_reliability.png", dpi=150)
    plt.close(fig)

    temp_scaling_result = {
        "fitted_temperature": T,
        "method": "scalar T minimizing plain (unweighted) BCE-with-logits NLL on VAL logits, log-space bounded search",
        "ranking_metrics_invariance_note": "sigmoid(x/T) for T>0 is a monotonic transform of x -> PR-AUC and ROC-AUC "
                                            "are mathematically unchanged by temperature scaling (confirmed numerically below). "
                                            "Temperature scaling recalibrates probability VALUES, not the ranking, so it cannot "
                                            "by itself change which images would be flagged at a FIXED, re-tuned threshold "
                                            "chosen via the sweep above -- its practical benefit is making the DEFAULT 0.5 "
                                            "cutoff (or any fixed, not-re-tuned cutoff) better calibrated/more trustworthy as "
                                            "a probability, and improving Brier/ECE.",
        "pr_auc": {"before": float(pr_auc_before), "after": float(pr_auc_after), "delta": float(pr_auc_after - pr_auc_before)},
        "roc_auc": {"before": float(roc_auc_before), "after": float(roc_auc_after), "delta": float(roc_auc_after - roc_auc_before)},
        "brier_score": {"before": brier_before, "after": brier_after, "delta": brier_after - brier_before},
        "ece_10bin": {"before": ece_before, "after": ece_after, "delta": ece_after - ece_before},
        "metrics_at_0.5_after_calibration": metrics_at(y_true, y_prob_calibrated, 0.5),
    }

    # ---------------------------------------------------------------- 6. FP analysis by class_name, at each candidate threshold
    fp_analysis = {}
    for name, r in [("0.5_baseline", baseline_05), ("max_accuracy", overall_best_acc),
                     ("recall_935", recall_935), ("recall_950", recall_950)]:
        if r is None:
            continue
        pred = (y_prob >= r["threshold"]).astype(int)
        fp_mask = (y_true == 0) & (pred == 1)
        fn_mask = (y_true == 1) & (pred == 0)
        fp_by_class = val_df.loc[fp_mask, "class_name"].value_counts().to_dict()
        fn_by_class = val_df.loc[fn_mask, "class_name"].value_counts().to_dict()
        fp_analysis[name] = {
            "threshold": r["threshold"], "n_fp": int(fp_mask.sum()), "n_fn": int(fn_mask.sum()),
            "fp_by_class_name": fp_by_class, "fn_by_class_name": fn_by_class,
            "fp_sick_non_tb_fraction": float(fp_by_class.get("sick_non_tb", 0) / max(1, fp_mask.sum())),
        }

    # ---------------------------------------------------------------- 7. Full comparison table + save
    results = {
        "selected_checkpoint": str(SELECTED_CKPT.relative_to(PROJECT_ROOT)),
        "n_val": int(len(y_true)), "n_positive": int(y_true.sum()), "n_negative": int((1 - y_true).sum()),
        "pr_auc_val": float(pr_auc_before), "roc_auc_val": float(roc_auc_before),
        "threshold_comparison": {
            "existing_0.5": baseline_05,
            "max_accuracy": overall_best_acc,
            "max_accuracy_with_recall_geq_0.935": recall_935,
            "max_accuracy_with_recall_geq_0.950": recall_950,
        },
        "temperature_scaling": temp_scaling_result,
        "false_positive_false_negative_analysis_by_class_name": fp_analysis,
    }
    (OUT_DIR / "threshold_calibration_metrics.json").write_text(json.dumps(results, indent=2, default=_json_default))

    pred_df = val_df.copy().reset_index(drop=True)
    pred_df["true_label"] = y_true.astype(int)
    pred_df["predicted_probability"] = y_prob
    pred_df["predicted_probability_calibrated_T"] = y_prob_calibrated
    pred_df.to_csv(OUT_DIR / "val_predictions_selected_model.csv", index=False)

    print("\n=== Experiment 5: Threshold sweep + temperature scaling — VALIDATION ONLY ===")
    print(f"Baseline @0.5        : acc={baseline_05['accuracy']:.4f} recall={baseline_05['recall']:.4f} prec={baseline_05['precision']:.4f}")
    print(f"Max-accuracy @{overall_best_acc['threshold']:.3f} : acc={overall_best_acc['accuracy']:.4f} recall={overall_best_acc['recall']:.4f}")
    if recall_935:
        print(f"Recall>=93.5% @{recall_935['threshold']:.3f} : acc={recall_935['accuracy']:.4f} recall={recall_935['recall']:.4f}")
    if recall_950:
        print(f"Recall>=95.0% @{recall_950['threshold']:.3f} : acc={recall_950['accuracy']:.4f} recall={recall_950['recall']:.4f}")
    print(f"Fitted temperature T={T:.4f} | Brier {brier_before:.4f}->{brier_after:.4f} | ECE {ece_before:.4f}->{ece_after:.4f}")
    print(f"Outputs written to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
