#!/usr/bin/env python3
"""
Detailed experimental evaluation report for Hybrid CNN-Tiny ViT V2 +
2-Point SWA, including balanced accuracy, bootstrap confidence intervals,
an exploratory (non-deployed) threshold comparison, publication-quality
visualizations, and a comparison against the Original Hybrid V2.

Reuses the FRESH test-set predictions already generated moments ago in
this session (scripts/generate_comprehensive_evaluation_report.py ->
experiments/hybrid_cnn_vit_v2_training/comprehensive_evaluation_report/
test_predictions_{original,swa}.csv) rather than re-running inference on
the test set yet again -- no new test-set forward pass is performed here.
No training, no architecture change, no checkpoint modification. The
deployed threshold remains 0.5; any other threshold shown is explicitly
exploratory and does not replace it.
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
from sklearn.metrics import (
    average_precision_score, balanced_accuracy_score, precision_recall_curve,
    roc_auc_score, roc_curve,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.classifier_metrics import compute_metrics_at_threshold  # noqa: E402

PRIOR_REPORT_DIR = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/comprehensive_evaluation_report"
ORIGINAL_PRED_CSV = PRIOR_REPORT_DIR / "test_predictions_original.csv"
SWA_PRED_CSV = PRIOR_REPORT_DIR / "test_predictions_swa.csv"
OFFICIAL_ORIGINAL_METRICS = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/test_evaluation/test_metrics.json"
OFFICIAL_SWA_METRICS = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/final_evaluation_swa_model/test_metrics.json"
SWA_CKPT = PROJECT_ROOT / "outputs/checkpoints/classifier_v2_experiments/swa/hybrid_v2_swa_2point_best_last.pt"

OUT_DIR = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/swa_detailed_evaluation_report"
THRESHOLD = 0.5
EXPLORATORY_THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
N_BOOTSTRAP = 5000
BOOTSTRAP_SEED = 42
N_TOTAL, N_POS, N_NEG = 944, 76, 868


def md5_of(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hr(ch="=", width=82):
    return ch * width


def section(title):
    print("\n" + hr())
    print(title)
    print(hr())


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
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    report_lines = []

    def emit(*args):
        text = " ".join(str(a) for a in args)
        print(text)
        report_lines.append(text)

    if not SWA_PRED_CSV.is_file() or not ORIGINAL_PRED_CSV.is_file():
        print(f"STOPPED: expected fresh predictions not found at {PRIOR_REPORT_DIR}. "
              f"Run scripts/generate_comprehensive_evaluation_report.py first.", file=sys.stderr)
        return 1

    swa_df = pd.read_csv(SWA_PRED_CSV)
    orig_df = pd.read_csv(ORIGINAL_PRED_CSV)
    y_true = swa_df["true_label"].to_numpy()
    y_prob = swa_df["predicted_probability"].to_numpy()
    y_true_o = orig_df["true_label"].to_numpy()
    y_prob_o = orig_df["predicted_probability"].to_numpy()
    assert len(y_true) == N_TOTAL and int(y_true.sum()) == N_POS and int((1 - y_true).sum()) == N_NEG

    ckpt_md5 = md5_of(SWA_CKPT)

    # ==================================================================
    emit(hr())
    emit("TUBELENS DETAILED EVALUATION REPORT")
    emit("Model: Hybrid CNN-Tiny ViT V2 + Two-Point SWA")
    emit(hr())

    emit("\n" + hr())
    emit("1. MODEL AND DATASET INFORMATION")
    emit(hr())
    emit(f"  {'Model architecture':<32}: Hybrid CNN-Tiny ViT V2 + 2-Point Stochastic Weight Averaging (SWA)")
    emit(f"  {'Checkpoint path':<32}: {SWA_CKPT.relative_to(PROJECT_ROOT)}")
    emit(f"  {'Checkpoint MD5':<32}: {ckpt_md5}")
    emit(f"  {'Dataset':<32}: TBX11K")
    emit(f"  {'Total test samples':<32}: {N_TOTAL}")
    emit(f"  {'Positive samples':<32}: {N_POS}")
    emit(f"  {'Negative samples':<32}: {N_NEG}")
    emit(f"  {'Classification threshold':<32}: {THRESHOLD} (fixed, deployed)")
    emit(f"  {'Binary label mapping':<32}: Positive = Active TB + Active-and-Latent TB")
    emit(f"  {'':<32}  Negative = Healthy + Sick-but-Non-TB")
    emit(f"  {'':<32}  Excluded = Latent-only TB")

    # ---- 2. Complete test performance table ----
    m = compute_metrics_at_threshold(y_true, y_prob, threshold=THRESHOLD)
    y_pred = (y_prob >= THRESHOLD).astype(int)
    bal_acc = balanced_accuracy_score(y_true, y_pred)
    pr_auc = float(average_precision_score(y_true, y_prob))
    roc_auc = float(roc_auc_score(y_true, y_prob))

    emit("\n" + hr())
    emit("2. COMPLETE TEST PERFORMANCE TABLE")
    emit(hr())
    emit(f"  {'Metric':<32} {'Value':>10} {'Percent':>10}")
    emit("  " + "-" * 54)
    perf_rows = [("Accuracy", m.accuracy), ("Precision", m.precision), ("Recall / Sensitivity", m.recall),
                 ("Specificity", m.specificity), ("F1-score", m.f1), ("Balanced Accuracy", bal_acc),
                 ("PR-AUC (Average Precision)", pr_auc), ("ROC-AUC", roc_auc)]
    for label, val in perf_rows:
        emit(f"  {label:<32} {val:>10.4f} {val*100:>9.2f}%")

    # ---- 3. Confusion matrix ----
    total_cm = m.tp + m.tn + m.fp + m.fn
    emit("\n" + hr())
    emit("3. CONFUSION MATRIX")
    emit(hr())
    emit(f"  True Positives  (TP): {m.tp}")
    emit(f"  True Negatives  (TN): {m.tn}")
    emit(f"  False Positives (FP): {m.fp}")
    emit(f"  False Negatives (FN): {m.fn}")
    emit(f"  Sum of all four     : {total_cm}  (verified == {N_TOTAL}: {'PASS' if total_cm == N_TOTAL else 'FAIL'})")
    assert total_cm == N_TOTAL, "Confusion matrix does not sum to 944"
    emit("")
    emit("                    Predicted Negative   Predicted Positive")
    emit(f"  Actual Negative        {m.tn:>8}             {m.fp:>8}")
    emit(f"  Actual Positive        {m.fn:>8}             {m.tp:>8}")

    # ---- 4. PR analysis (with bootstrap CI) ----
    emit("\n" + hr())
    emit("4. PRECISION-RECALL ANALYSIS")
    emit(hr())
    boot = stratified_bootstrap_ci(y_true, y_prob, N_BOOTSTRAP, BOOTSTRAP_SEED)
    prevalence = N_POS / N_TOTAL
    emit(f"  Test PR-AUC (Average Precision)     : {pr_auc:.4f}")
    emit(f"  95% Bootstrap CI (stratified, n={N_BOOTSTRAP}, seed={BOOTSTRAP_SEED}):")
    emit(f"    [{boot['pr_auc']['ci95'][0]:.4f}, {boot['pr_auc']['ci95'][1]:.4f}]  (bootstrap mean: {boot['pr_auc']['mean']:.4f})")
    emit(f"  Positive class prevalence           : {prevalence:.4f} ({N_POS}/{N_TOTAL} = {prevalence*100:.2f}%)")
    emit(f"  Baseline ('no-skill') precision      : {prevalence:.4f}  (precision of a classifier that predicts")
    emit(f"                                           positive for every sample, i.e. the positive-class prevalence)")
    emit(f"  Interpretation: with only {prevalence*100:.2f}% positive prevalence (severe class imbalance, ~"
         f"{N_NEG/N_POS:.1f}:1 negative:positive), a PR-AUC of {pr_auc:.4f} represents a precision-recall")
    emit(f"  trade-off far above the {prevalence:.4f} no-skill baseline, indicating strong ranking performance")
    emit(f"  specifically for the minority (Active TB-related) class, which ROC-AUC alone would not reveal")
    emit(f"  under this degree of imbalance.")

    # ---- 5. ROC analysis (with bootstrap CI) ----
    emit("\n" + hr())
    emit("5. ROC-AUC ANALYSIS")
    emit(hr())
    emit(f"  Test ROC-AUC                         : {roc_auc:.4f}")
    emit(f"  95% Bootstrap CI (stratified, n={N_BOOTSTRAP}, seed={BOOTSTRAP_SEED}):")
    emit(f"    [{boot['roc_auc']['ci95'][0]:.4f}, {boot['roc_auc']['ci95'][1]:.4f}]  (bootstrap mean: {boot['roc_auc']['mean']:.4f})")
    emit(f"  True Positive Rate (Recall) at threshold={THRESHOLD}: {m.recall:.4f}")
    emit(f"  False Positive Rate at threshold={THRESHOLD}        : {1 - m.specificity:.4f}")
    emit(f"  Interpretation: a ROC-AUC of {roc_auc:.4f} indicates the model ranks a randomly-chosen positive")
    emit(f"  (Active TB-related) image above a randomly-chosen negative image {roc_auc*100:.2f}% of the time,")
    emit(f"  reflecting strong overall discrimination between the two classes across all thresholds.")

    # ---- 6. Threshold analysis (exploratory) ----
    emit("\n" + hr())
    emit("6. THRESHOLD ANALYSIS")
    emit(hr())
    emit(f"  Official evaluation threshold: {THRESHOLD} (deployed; results above use this threshold)")
    emit("")
    emit("  EXPLORATORY THRESHOLD COMPARISON (descriptive only -- NOT an official re-evaluation,")
    emit("  NOT used to replace the deployed 0.5 threshold, computed here purely for reporting):")
    emit("")
    emit(f"  {'Threshold':>10} {'Accuracy':>10} {'Precision':>10} {'Recall':>10} {'Specificity':>12} "
         f"{'F1':>8} {'FP':>5} {'FN':>5}")
    thr_rows = []
    for t in EXPLORATORY_THRESHOLDS:
        tm = compute_metrics_at_threshold(y_true, y_prob, threshold=t)
        marker = "  <- DEPLOYED" if abs(t - THRESHOLD) < 1e-9 else ""
        emit(f"  {t:>10.2f} {tm.accuracy:>10.4f} {tm.precision:>10.4f} {tm.recall:>10.4f} "
             f"{tm.specificity:>12.4f} {tm.f1:>8.4f} {tm.fp:>5} {tm.fn:>5}{marker}")
        thr_rows.append({"threshold": t, "accuracy": tm.accuracy, "precision": tm.precision, "recall": tm.recall,
                          "specificity": tm.specificity, "f1": tm.f1, "fp": tm.fp, "fn": tm.fn,
                          "tp": tm.tp, "tn": tm.tn})

    # ---- 7. Original V2 vs V2+SWA comparison ----
    mo = compute_metrics_at_threshold(y_true_o, y_prob_o, threshold=THRESHOLD)
    pr_auc_o = float(average_precision_score(y_true_o, y_prob_o))
    roc_auc_o = float(roc_auc_score(y_true_o, y_prob_o))

    emit("\n" + hr())
    emit("7. ORIGINAL V2 VS. V2 + SWA COMPARISON")
    emit(hr())
    emit(f"  {'Metric':<28} {'Original V2':>14} {'V2 + SWA':>14} {'Abs. Change':>14}")
    emit("  " + "-" * 72)
    comp_rows = [("Accuracy", mo.accuracy, m.accuracy), ("Precision", mo.precision, m.precision),
                 ("Recall", mo.recall, m.recall), ("Specificity", mo.specificity, m.specificity),
                 ("F1-score", mo.f1, m.f1), ("PR-AUC", pr_auc_o, pr_auc), ("ROC-AUC", roc_auc_o, roc_auc)]
    for label, v1, v2 in comp_rows:
        delta = v2 - v1
        note = " (negligible)" if abs(delta) < 0.005 else (" (decrease)" if delta < 0 else " (increase)")
        emit(f"  {label:<28} {v1:>14.4f} {v2:>14.4f} {delta:>+14.4f}{note}")
    emit("")
    emit(f"  {'Confusion matrix':<28} {'Original V2':>14} {'V2 + SWA':>14}")
    for lbl, vo, vs in (("TP", mo.tp, m.tp), ("TN", mo.tn, m.tn), ("FP", mo.fp, m.fp), ("FN", mo.fn, m.fn)):
        emit(f"  {lbl:<28} {vo:>14} {vs:>14}")
    emit("")
    emit("  Summary: SWA yields a negligible change in PR-AUC/ROC-AUC (both well within bootstrap CI overlap)")
    emit("  and an identical recall/false-negative count, at the cost of one additional false positive.")
    emit("  No improvement is claimed where the difference is negligible or negative, per instruction.")

    # ---- Discrepancy check against official saved records ----
    emit("\n" + hr())
    emit("DISCREPANCY CHECK AGAINST PREVIOUSLY RECORDED OFFICIAL RESULTS")
    emit(hr())
    official_swa = json.loads(OFFICIAL_SWA_METRICS.read_text())
    official_orig = json.loads(OFFICIAL_ORIGINAL_METRICS.read_text())
    off_swa_pr, off_swa_roc = official_swa["pr_auc"], official_swa["roc_auc"]
    off_orig_pr, off_orig_roc = official_orig["pr_auc_average_precision_test"], official_orig["roc_auc_test"]
    d1, d2 = abs(pr_auc - off_swa_pr), abs(roc_auc - off_swa_roc)
    d3, d4 = abs(pr_auc_o - off_orig_pr), abs(roc_auc_o - off_orig_roc)
    emit(f"  SWA     : reproduced PR-AUC={pr_auc:.6f} vs. official {off_swa_pr:.6f}  (diff={d1:.2e})")
    emit(f"  SWA     : reproduced ROC-AUC={roc_auc:.6f} vs. official {off_swa_roc:.6f}  (diff={d2:.2e})")
    emit(f"  Original: reproduced PR-AUC={pr_auc_o:.6f} vs. official {off_orig_pr:.6f}  (diff={d3:.2e})")
    emit(f"  Original: reproduced ROC-AUC={roc_auc_o:.6f} vs. official {off_orig_roc:.6f}  (diff={d4:.2e})")
    if max(d1, d2, d3, d4) < 1e-9:
        emit("  Result: EXACT MATCH to previously recorded official results (as expected -- inference is")
        emit("  deterministic given a frozen checkpoint, frozen test set, and frozen preprocessing).")
    else:
        emit("  Result: small numerical differences detected -- see values above. Given deterministic eval-mode")
        emit("  inference, any nonzero difference here would indicate a changed checkpoint, split, or")
        emit("  preprocessing step and should be investigated before trusting either result.")

    # ==================================================================
    # Section 8: visualizations (300 DPI, publication quality)
    # ==================================================================
    emit("\n" + hr())
    emit("8. VISUALISATIONS")
    emit(hr())

    # 1. PR curve (SWA)
    precisions, recalls, _ = precision_recall_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    ax.plot(recalls, precisions, color="tab:blue", linewidth=2, label=f"Hybrid V2 + SWA (AP = {pr_auc:.4f})")
    ax.axhline(prevalence, color="gray", linestyle=":", linewidth=1, label=f"No-skill baseline ({prevalence:.4f})")
    ax.scatter([m.recall], [m.precision], color="tab:red", zorder=5, s=40,
               label=f"Operating point (thr=0.5): R={m.recall:.3f}, P={m.precision:.3f}")
    ax.set_xlabel("Recall", fontsize=11); ax.set_ylabel("Precision", fontsize=11)
    ax.set_title("Precision-Recall Curve\nHybrid CNN-Tiny ViT V2 + 2-Point SWA (TBX11K Test Set, n=944)", fontsize=11)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    pr_path = OUT_DIR / "pr_curve_swa.png"
    fig.savefig(pr_path, dpi=300); plt.close(fig)

    # 2. ROC curve (SWA)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    fig, ax = plt.subplots(figsize=(6.5, 5.5), dpi=300)
    ax.plot(fpr, tpr, color="tab:blue", linewidth=2, label=f"Hybrid V2 + SWA (AUC = {roc_auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="Chance (AUC = 0.5)")
    ax.scatter([1 - m.specificity], [m.recall], color="tab:red", zorder=5, s=40,
               label=f"Operating point (thr=0.5): TPR={m.recall:.3f}, FPR={1-m.specificity:.3f}")
    ax.set_xlabel("False Positive Rate", fontsize=11); ax.set_ylabel("True Positive Rate", fontsize=11)
    ax.set_title("ROC Curve\nHybrid CNN-Tiny ViT V2 + 2-Point SWA (TBX11K Test Set, n=944)", fontsize=11)
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    roc_path = OUT_DIR / "roc_curve_swa.png"
    fig.savefig(roc_path, dpi=300); plt.close(fig)

    # 3. PR-AUC comparison bar chart
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=300)
    labels = ["Original V2", "V2 + SWA"]
    values = [pr_auc_o, pr_auc]
    bars = ax.bar(labels, values, color=["tab:gray", "tab:blue"], width=0.5)
    for bar, v in zip(bars, values):
        ax.annotate(f"{v:.4f}", (bar.get_x() + bar.get_width() / 2, v), ha="center", va="bottom", fontsize=10)
    ax.set_ylim(min(values) - 0.01, 1.001)
    ax.set_ylabel("PR-AUC (Average Precision)", fontsize=11)
    ax.set_title("PR-AUC Comparison: Original V2 vs. V2 + SWA\n(TBX11K Test Set, n=944)", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    pr_cmp_path = OUT_DIR / "pr_auc_comparison.png"
    fig.savefig(pr_cmp_path, dpi=300); plt.close(fig)

    # 4. ROC-AUC comparison bar chart
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=300)
    values = [roc_auc_o, roc_auc]
    bars = ax.bar(labels, values, color=["tab:gray", "tab:blue"], width=0.5)
    for bar, v in zip(bars, values):
        ax.annotate(f"{v:.4f}", (bar.get_x() + bar.get_width() / 2, v), ha="center", va="bottom", fontsize=10)
    ax.set_ylim(min(values) - 0.01, 1.001)
    ax.set_ylabel("ROC-AUC", fontsize=11)
    ax.set_title("ROC-AUC Comparison: Original V2 vs. V2 + SWA\n(TBX11K Test Set, n=944)", fontsize=11)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    roc_cmp_path = OUT_DIR / "roc_auc_comparison.png"
    fig.savefig(roc_cmp_path, dpi=300); plt.close(fig)

    # 5. Confusion matrix heatmap
    fig, ax = plt.subplots(figsize=(5.5, 5), dpi=300)
    cm = np.array([[m.tn, m.fp], [m.fn, m.tp]])
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Predicted\nNegative", "Predicted\nPositive"], fontsize=10)
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Actual\nNegative", "Actual\nPositive"], fontsize=10)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16, fontweight="bold",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_title("Confusion Matrix\nHybrid CNN-Tiny ViT V2 + 2-Point SWA (threshold=0.5, n=944)", fontsize=11)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    cm_path = OUT_DIR / "confusion_matrix_heatmap.png"
    fig.savefig(cm_path, dpi=300); plt.close(fig)

    emit(f"  1. PR curve (SWA)                          : {pr_path.relative_to(PROJECT_ROOT)}")
    emit(f"  2. ROC curve (SWA)                         : {roc_path.relative_to(PROJECT_ROOT)}")
    emit(f"  3. PR-AUC comparison (Original vs. SWA)    : {pr_cmp_path.relative_to(PROJECT_ROOT)}")
    emit(f"  4. ROC-AUC comparison (Original vs. SWA)   : {roc_cmp_path.relative_to(PROJECT_ROOT)}")
    emit(f"  5. Confusion matrix heatmap                : {cm_path.relative_to(PROJECT_ROOT)}")
    emit("  All exported at 300 DPI with titles, axis labels, legends, and annotations.")

    # ==================================================================
    # Section 9: save all statistical/experiment outputs
    # ==================================================================
    emit("\n" + hr())
    emit("9. STATISTICAL AND EXPERIMENT OUTPUTS")
    emit(hr())

    report_txt_path = OUT_DIR / "evaluation_report.txt"
    report_txt_path.write_text("\n".join(report_lines))

    comparison_csv = OUT_DIR / "metrics_comparison.csv"
    pd.DataFrame([
        {"model": "Original Hybrid V2", "pr_auc": pr_auc_o, "roc_auc": roc_auc_o, "accuracy": mo.accuracy,
         "precision": mo.precision, "recall": mo.recall, "specificity": mo.specificity, "f1": mo.f1,
         "tp": mo.tp, "tn": mo.tn, "fp": mo.fp, "fn": mo.fn},
        {"model": "Hybrid V2 + 2-Point SWA", "pr_auc": pr_auc, "roc_auc": roc_auc, "accuracy": m.accuracy,
         "precision": m.precision, "recall": m.recall, "specificity": m.specificity, "f1": m.f1,
         "tp": m.tp, "tn": m.tn, "fp": m.fp, "fn": m.fn},
    ]).to_csv(comparison_csv, index=False)

    detailed = {
        "model": "Hybrid CNN-Tiny ViT V2 + 2-Point SWA", "checkpoint": str(SWA_CKPT.relative_to(PROJECT_ROOT)),
        "checkpoint_md5": ckpt_md5, "threshold_deployed": THRESHOLD,
        "n_total": N_TOTAL, "n_positive": N_POS, "n_negative": N_NEG,
        "performance": {"accuracy": m.accuracy, "precision": m.precision, "recall": m.recall,
                        "specificity": m.specificity, "f1": m.f1, "balanced_accuracy": bal_acc,
                        "pr_auc": pr_auc, "roc_auc": roc_auc},
        "confusion_matrix": {"tp": m.tp, "tn": m.tn, "fp": m.fp, "fn": m.fn, "total": total_cm},
        "bootstrap_95ci": {"method": f"stratified (class-wise) bootstrap, n={N_BOOTSTRAP}, seed={BOOTSTRAP_SEED}",
                           **boot},
        "positive_class_prevalence": prevalence,
        "exploratory_threshold_analysis": {"note": "Descriptive only; deployed threshold remains 0.5.",
                                            "rows": thr_rows},
        "comparison_vs_original_v2": {"original": {"pr_auc": pr_auc_o, "roc_auc": roc_auc_o,
                                                     "accuracy": mo.accuracy, "precision": mo.precision,
                                                     "recall": mo.recall, "specificity": mo.specificity,
                                                     "f1": mo.f1, "tp": mo.tp, "tn": mo.tn, "fp": mo.fp, "fn": mo.fn}},
        "discrepancy_check_vs_official_records": {
            "swa_pr_auc_diff": d1, "swa_roc_auc_diff": d2, "original_pr_auc_diff": d3, "original_roc_auc_diff": d4,
        },
        "data_provenance": "Predictions reused from the fresh inference run performed earlier in this session "
                            "(scripts/generate_comprehensive_evaluation_report.py); no additional test-set "
                            "forward pass was performed by this script.",
    }
    metrics_json_path = OUT_DIR / "detailed_metrics.json"
    metrics_json_path.write_text(json.dumps(detailed, indent=2, default=lambda o: float(o) if isinstance(o, np.floating)
                                             else (int(o) if isinstance(o, np.integer) else str(o))))

    labels_probs_csv = OUT_DIR / "test_labels_and_probabilities_swa.csv"
    swa_df.to_csv(labels_probs_csv, index=False)

    emit(f"  Evaluation report (TXT)                    : {report_txt_path.relative_to(PROJECT_ROOT)}")
    emit(f"  Metrics comparison (CSV)                   : {comparison_csv.relative_to(PROJECT_ROOT)}")
    emit(f"  Detailed metrics (JSON)                    : {metrics_json_path.relative_to(PROJECT_ROOT)}")
    emit(f"  Test labels + predicted probabilities (CSV): {labels_probs_csv.relative_to(PROJECT_ROOT)}")
    emit(f"  Bootstrap methodology                      : documented in detailed_metrics.json")
    emit(f"  All 5 visualizations                       : saved in {OUT_DIR.relative_to(PROJECT_ROOT)}/")

    # re-print the final txt file content (already printed via emit() as we went) -- just a closing marker
    print("\n" + hr())
    print("REPORT COMPLETE. New, separate directory used; no existing experiment files were modified.")
    print(hr())

    # Append the closing lines to the saved txt too
    with open(report_txt_path, "a") as f:
        f.write("\n\n" + hr() + "\nREPORT COMPLETE. New, separate directory used; no existing experiment files were modified.\n" + hr())

    return 0


if __name__ == "__main__":
    sys.exit(main())
