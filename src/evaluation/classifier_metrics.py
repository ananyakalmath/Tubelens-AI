"""
Evaluation metrics for the Active-TB-vs-Non-TB classifier (Phase 5, Task 4).

All functions operate on plain numpy arrays (true binary labels, predicted
probabilities) so they can be used identically for the CNN-only, ViT-only,
and Hybrid arms. Positive-class recall/sensitivity is treated as a
first-class citizen (not an afterthought) per the project's explicit
instruction that missing an Active TB case is the costlier error.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


@dataclass
class ClassificationMetrics:
    threshold: float
    accuracy: float
    precision: float
    recall: float          # sensitivity, positive class
    specificity: float     # recall of the negative class
    f1: float
    roc_auc: float
    pr_auc: float           # average precision
    tn: int
    fp: int
    fn: int
    tp: int


def compute_metrics_at_threshold(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> ClassificationMetrics:
    """All metrics at a single fixed decision threshold. roc_auc/pr_auc are
    threshold-independent and are computed once over the full probability
    range regardless of `threshold`."""
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    accuracy = (tp + tn) / max(1, (tp + tn + fp + fn))
    precision = tp / max(1, (tp + fp))
    recall = tp / max(1, (tp + fn))             # sensitivity
    specificity = tn / max(1, (tn + fp))
    f1 = 2 * precision * recall / max(1e-12, (precision + recall))

    # ROC-AUC/PR-AUC need both classes present; guard against a degenerate split.
    if len(np.unique(y_true)) < 2:
        roc_auc, pr_auc = float("nan"), float("nan")
    else:
        roc_auc = roc_auc_score(y_true, y_prob)
        pr_auc = average_precision_score(y_true, y_prob)

    return ClassificationMetrics(
        threshold=threshold, accuracy=accuracy, precision=precision, recall=recall,
        specificity=specificity, f1=f1, roc_auc=roc_auc, pr_auc=pr_auc,
        tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp),
    )


def find_threshold_for_target_recall(y_true: np.ndarray, y_prob: np.ndarray, target_recall: float = 0.90) -> float:
    """Return the HIGHEST decision threshold that still achieves at least
    `target_recall` on the given data — i.e. the least aggressive threshold
    satisfying the recall floor, maximizing the precision obtainable at
    that recall. Returns 0.0 (classify everything positive) if the target
    recall is unreachable at any threshold up to 1.0."""
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    # precision_recall_curve returns recall in DEscending order as threshold increases;
    # thresholds has len = len(recalls) - 1.
    eligible = [t for p, r, t in zip(precisions[:-1], recalls[:-1], thresholds) if r >= target_recall]
    return max(eligible) if eligible else 0.0


def full_report(y_true: np.ndarray, y_prob: np.ndarray, recall_target: float = 0.90) -> dict:
    """Metrics at default threshold 0.5 AND at a threshold chosen to hit
    `recall_target`, per the brief's explicit emphasis on positive-class
    recall. Both are reported, neither replaces the other."""
    default = compute_metrics_at_threshold(y_true, y_prob, threshold=0.5)
    recall_threshold = find_threshold_for_target_recall(y_true, y_prob, recall_target)
    at_recall_target = compute_metrics_at_threshold(y_true, y_prob, threshold=recall_threshold)
    return {
        "default_threshold_0.5": default,
        f"recall_prioritized_threshold_target_{recall_target}": at_recall_target,
    }
