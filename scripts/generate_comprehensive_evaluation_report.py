#!/usr/bin/env python3
"""
Comprehensive, professionally-formatted evaluation report for TUBELENS,
covering BOTH the original Hybrid CNN-Tiny ViT V2 checkpoint and the
Hybrid V2 + 2-point SWA checkpoint, on the official 944-image test set.

This is a FRESH inference run (explicitly requested by the user as a
re-run, not a redisplay of the existing official evaluation records under
test_evaluation/ and final_evaluation_swa_model/, which are NEVER
modified or overwritten by this script -- all outputs here go to a new,
separate directory).

Reuses, unmodified: src/models/hybrid_cnn_vit_v2.py,
src/training/classifier_dataset.py, src/evaluation/classifier_metrics.py.
No training, no architecture change, no threshold change (fixed at 0.5),
no checkpoint modification.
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
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve
from torch.utils.data import DataLoader

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.classifier_metrics import compute_metrics_at_threshold  # noqa: E402
from src.models.hybrid_cnn_vit_v2 import HybridCNNViTV2  # noqa: E402
from src.training.classifier_dataset import ActiveTBClassifierDataset  # noqa: E402
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402

logger = get_logger("generate_comprehensive_evaluation_report")

MODELS = {
    "Original Hybrid CNN-Tiny ViT V2": {
        "checkpoint": PROJECT_ROOT / "outputs/checkpoints/classifier_v2/hybrid_v2/hybrid_v2_best.pt",
        "expected_md5": "84820692018fa5e6d32bf3ad6f544d51",
        "short": "original",
    },
    "Hybrid CNN-Tiny ViT V2 + 2-Point SWA": {
        "checkpoint": PROJECT_ROOT / "outputs/checkpoints/classifier_v2_experiments/swa/hybrid_v2_swa_2point_best_last.pt",
        "expected_md5": "66976cd63e4d2cd5894c693fff841e3b",
        "short": "swa",
    },
}
THRESHOLD = 0.5
EXPECTED_TEST = {"total": 944, "positive": 76, "negative": 868}
OUT_DIR = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/comprehensive_evaluation_report"


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hr(ch="=", width=78):
    return ch * width


def section(title):
    print("\n" + hr())
    print(title)
    print(hr())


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


def build_model(hcfg, device):
    return HybridCNNViTV2(
        img_size=hcfg["input_size"], cnn_base_channels=hcfg["cnn_base_channels"],
        vit_embed_dim=hcfg["vit_embed_dim"], vit_depth=hcfg["vit_depth"], vit_num_heads=hcfg["vit_num_heads"],
        vit_mlp_ratio=hcfg["vit_mlp_ratio"], vit_attn_dropout=hcfg["vit_attn_dropout"],
        vit_drop_path_rate=hcfg["vit_drop_path_rate"], head_hidden_dim=hcfg["head_hidden_dim"],
        head_dropout=hcfg["head_dropout"], initial_vit_gate=hcfg["initial_vit_gate"],
    ).to(device)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/hybrid_cnn_vit_v2.yaml")
    hcfg = cfg["hybrid_cnn_vit_v2_training"]
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    split_dir = resolve_path(hcfg["split_dir"])
    processed_dir = resolve_path(hcfg["processed_dir"])

    # ---- Pre-flight verification ----
    section("PRE-FLIGHT VERIFICATION")
    for name, info in MODELS.items():
        if not info["checkpoint"].is_file():
            print(f"STOPPED: checkpoint not found for '{name}': {info['checkpoint']}")
            print("Explanation: this checkpoint must exist on disk before evaluation can proceed. "
                  "Re-run the training/SWA step that produces it, or confirm the path.")
            return 1
        actual_md5 = md5_of(info["checkpoint"])
        if actual_md5 != info["expected_md5"]:
            print(f"STOPPED: MD5 mismatch for '{name}'. Expected {info['expected_md5']}, got {actual_md5}.")
            print("Explanation: the checkpoint has changed since it was last verified -- refusing to evaluate "
                  "a checkpoint that may not be the one intended.")
            return 1
        print(f"  [OK] {name}")
        print(f"       checkpoint: {info['checkpoint'].relative_to(PROJECT_ROOT)}")
        print(f"       MD5 verified: {actual_md5}")

    test_df = pd.read_csv(split_dir / "test.csv")
    n_total = len(test_df)
    n_pos = int((test_df.binary_label == "positive").sum())
    n_neg = int((test_df.binary_label == "negative").sum())
    if (n_total, n_pos, n_neg) != (EXPECTED_TEST["total"], EXPECTED_TEST["positive"], EXPECTED_TEST["negative"]):
        print(f"STOPPED: test.csv shape mismatch: got total={n_total} pos={n_pos} neg={n_neg}, "
              f"expected {EXPECTED_TEST}.")
        print("Explanation: the official test manifest must have exactly 944/76/868 images; "
              "a different shape indicates the split has changed and must be investigated before evaluating.")
        return 1
    print(f"  [OK] Test manifest verified: {n_total} images ({n_pos} positive / {n_neg} negative)")
    print(f"       Dataset: TBX11K (Active TB-related vs. Non-TB binary mapping)")
    print(f"       Split file: {(split_dir / 'test.csv').relative_to(PROJECT_ROOT)}")
    print(f"       Classification threshold: {THRESHOLD} (fixed, not tuned)")

    # ---- Run fresh inference for both models ----
    results = {}
    for name, info in MODELS.items():
        model = build_model(hcfg, device)
        ckpt = torch.load(info["checkpoint"], map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        ds = ActiveTBClassifierDataset(split_dir / "test.csv", processed_dir, target_size=hcfg["input_size"],
                                        augment=False, normalize_mean=tuple(hcfg["normalize_mean"]),
                                        normalize_std=tuple(hcfg["normalize_std"]))
        loader = DataLoader(ds, batch_size=16, shuffle=False, drop_last=False)
        logger.info("Running FRESH inference for '%s' on test.csv (n=%d)...", name, len(ds))
        y_true, y_prob = collect(model, loader, device)
        m = compute_metrics_at_threshold(y_true, y_prob, threshold=THRESHOLD)
        pr_auc = float(average_precision_score(y_true, y_prob))
        roc_auc = float(roc_auc_score(y_true, y_prob))
        total_cm = m.tp + m.tn + m.fp + m.fn
        assert total_cm == EXPECTED_TEST["total"], \
            f"Confusion matrix total {total_cm} != {EXPECTED_TEST['total']} for {name}"
        results[name] = {"info": info, "y_true": y_true, "y_prob": y_prob, "metrics": m,
                          "pr_auc": pr_auc, "roc_auc": roc_auc, "cm_total": total_cm}

        pred_df = test_df.copy().reset_index(drop=True)
        pred_df["true_label"] = y_true.astype(int)
        pred_df["predicted_probability"] = y_prob
        pred_df["predicted_label_at_0.5"] = (y_prob >= THRESHOLD).astype(int)
        pred_path = OUT_DIR / f"test_predictions_{info['short']}.csv"
        pred_df.to_csv(pred_path, index=False)
        info["predictions_path"] = pred_path

    # ---- Section 1 & 2 & 3 per model ----
    for name, r in results.items():
        info, m = r["info"], r["metrics"]
        section(f"1. MODEL AND DATASET INFORMATION — {name}")
        print(f"  {'Model name':<28}: {name}")
        print(f"  {'Checkpoint path':<28}: {info['checkpoint'].relative_to(PROJECT_ROOT)}")
        print(f"  {'Checkpoint MD5':<28}: {md5_of(info['checkpoint'])}")
        print(f"  {'Dataset name':<28}: TBX11K (Active TB-related vs. Non-TB)")
        print(f"  {'Total test images':<28}: {EXPECTED_TEST['total']}")
        print(f"  {'Positive samples':<28}: {EXPECTED_TEST['positive']}")
        print(f"  {'Negative samples':<28}: {EXPECTED_TEST['negative']}")
        print(f"  {'Classification threshold':<28}: {THRESHOLD}")

        section(f"2. CLASSIFICATION PERFORMANCE — {name}")
        print(f"  {'Metric':<28} {'Value':>10} {'Percent':>10}")
        print("  " + "-" * 50)
        rows = [("Accuracy", m.accuracy), ("Precision", m.precision), ("Recall (Sensitivity)", m.recall),
                ("Specificity", m.specificity), ("F1-score", m.f1), ("PR-AUC (Average Precision)", r["pr_auc"]),
                ("ROC-AUC", r["roc_auc"])]
        for label, val in rows:
            print(f"  {label:<28} {val:>10.4f} {val*100:>9.2f}%")

        section(f"3. CONFUSION MATRIX — {name}")
        print(f"  True Positives  (TP): {m.tp}")
        print(f"  True Negatives  (TN): {m.tn}")
        print(f"  False Positives (FP): {m.fp}")
        print(f"  False Negatives (FN): {m.fn}")
        print(f"  Total (TP+TN+FP+FN) : {r['cm_total']}  (verified == {EXPECTED_TEST['total']}: "
              f"{'PASS' if r['cm_total'] == EXPECTED_TEST['total'] else 'FAIL'})")
        print()
        print("                    Predicted Negative   Predicted Positive")
        print(f"  Actual Negative        {m.tn:>8}             {m.fp:>8}")
        print(f"  Actual Positive        {m.fn:>8}             {m.tp:>8}")

    # ---- Section 4: comparison table ----
    names = list(results.keys())
    r1, r2 = results[names[0]], results[names[1]]
    section("4. MODEL COMPARISON — Original vs. Original + 2-Point SWA")
    header = f"  {'Metric':<28} {'Original V2':>14} {'V2 + SWA':>14} {'Abs. Change':>14}"
    print(header)
    print("  " + "-" * 72)
    comp_rows = [
        ("Accuracy", r1["metrics"].accuracy, r2["metrics"].accuracy),
        ("Precision", r1["metrics"].precision, r2["metrics"].precision),
        ("Recall (Sensitivity)", r1["metrics"].recall, r2["metrics"].recall),
        ("Specificity", r1["metrics"].specificity, r2["metrics"].specificity),
        ("F1-score", r1["metrics"].f1, r2["metrics"].f1),
        ("PR-AUC", r1["pr_auc"], r2["pr_auc"]),
        ("ROC-AUC", r1["roc_auc"], r2["roc_auc"]),
    ]
    for label, v1, v2 in comp_rows:
        print(f"  {label:<28} {v1:>14.4f} {v2:>14.4f} {v2 - v1:>+14.4f}")
    print()
    print(f"  {'Confusion matrix':<28} {'Original V2':>14} {'V2 + SWA':>14}")
    for lbl in ("tp", "tn", "fp", "fn"):
        print(f"  {lbl.upper():<28} {getattr(r1['metrics'], lbl):>14} {getattr(r2['metrics'], lbl):>14}")

    # ---- Section 5: PR and ROC curves ----
    section("5. PR AND ROC CURVE GENERATION")
    fig, ax = plt.subplots(figsize=(7, 6), dpi=200)
    for name, r in results.items():
        precisions, recalls, _ = precision_recall_curve(r["y_true"], r["y_prob"])
        ax.plot(recalls, precisions, label=f"{name} (AP={r['pr_auc']:.4f})", linewidth=2)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall Curve — TUBELENS Test Set (n=944)")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="lower left")
    fig.tight_layout()
    pr_path = OUT_DIR / "pr_curve.png"
    fig.savefig(pr_path, dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6), dpi=200)
    for name, r in results.items():
        fpr, tpr, _ = roc_curve(r["y_true"], r["y_prob"])
        ax.plot(fpr, tpr, label=f"{name} (AUC={r['roc_auc']:.4f})", linewidth=2)
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1, label="Chance")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve — TUBELENS Test Set (n=944)")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout()
    roc_path = OUT_DIR / "roc_curve.png"
    fig.savefig(roc_path, dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=200)
    for ax, (name, r) in zip(axes, results.items()):
        m = r["metrics"]
        cm = np.array([[m.tn, m.fp], [m.fn, m.tp]])
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Pred Neg", "Pred Pos"])
        ax.set_yticks([0, 1]); ax.set_yticklabels(["True Neg", "True Pos"])
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
        ax.set_title(name, fontsize=9)
    fig.suptitle("Confusion Matrices — TUBELENS Test Set (n=944)", fontsize=11)
    fig.tight_layout()
    cm_path = OUT_DIR / "confusion_matrix.png"
    fig.savefig(cm_path, dpi=200)
    plt.close(fig)

    print(f"  Precision-Recall curve saved to : {pr_path.relative_to(PROJECT_ROOT)}")
    print(f"  ROC curve saved to              : {roc_path.relative_to(PROJECT_ROOT)}")
    print(f"  Confusion matrix plot saved to  : {cm_path.relative_to(PROJECT_ROOT)}")

    # ---- Section 6: save consolidated outputs ----
    section("6. SAVED EXPERIMENT OUTPUTS")
    summary_rows = []
    detailed = {}
    for name, r in results.items():
        m, info = r["metrics"], r["info"]
        row = {"model": name, "checkpoint": str(info["checkpoint"].relative_to(PROJECT_ROOT)),
               "checkpoint_md5": md5_of(info["checkpoint"]), "threshold": THRESHOLD,
               "n_total": EXPECTED_TEST["total"], "n_positive": EXPECTED_TEST["positive"],
               "n_negative": EXPECTED_TEST["negative"],
               "accuracy": m.accuracy, "precision": m.precision, "recall": m.recall,
               "specificity": m.specificity, "f1": m.f1, "pr_auc": r["pr_auc"], "roc_auc": r["roc_auc"],
               "tp": m.tp, "tn": m.tn, "fp": m.fp, "fn": m.fn, "confusion_matrix_total": r["cm_total"]}
        summary_rows.append(row)
        detailed[name] = row

    summary_csv = OUT_DIR / "evaluation_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False)
    metrics_json = OUT_DIR / "detailed_metrics.json"
    metrics_json.write_text(json.dumps(detailed, indent=2, default=lambda o: float(o) if isinstance(o, np.floating)
                                        else (int(o) if isinstance(o, np.integer) else str(o))))

    print(f"  Evaluation summary (CSV)        : {summary_csv.relative_to(PROJECT_ROOT)}")
    print(f"  Detailed metrics (JSON)         : {metrics_json.relative_to(PROJECT_ROOT)}")
    for name, info in MODELS.items():
        print(f"  Predictions CSV [{info['short']:>8}]      : {info['predictions_path'].relative_to(PROJECT_ROOT)}")
    print(f"  PR curve (PNG)                  : {pr_path.relative_to(PROJECT_ROOT)}")
    print(f"  ROC curve (PNG)                 : {roc_path.relative_to(PROJECT_ROOT)}")
    print(f"  Confusion matrix (PNG)          : {cm_path.relative_to(PROJECT_ROOT)}")

    print("\n" + hr())
    print("NOTE: This was a FRESH inference run on the official test set, explicitly requested as a")
    print("re-evaluation. The existing official evaluation records under test_evaluation/ and")
    print("final_evaluation_swa_model/ were NOT read, modified, or overwritten by this run.")
    print(hr())
    return 0


if __name__ == "__main__":
    sys.exit(main())
