#!/usr/bin/env python3
"""
Four-method prevalence-estimation comparison on VALIDATION DATA ONLY,
using group-aware, stratified cross-fitting (two directions, halves
swapped). Test set is NOT loaded anywhere in this script. Pure post-hoc
statistical analysis of already-saved prediction CSVs -- no model
inference, no checkpoint/threshold/VLM/Grad-CAM modification.

Methods compared (fixed in advance, not chosen after seeing results):
  1. Rogan-Gladen @ threshold 0.5 (project baseline).
  2. Rogan-Gladen @ the Youden's-J-optimal threshold, found on the
     CALIBRATION half only, applied to the EVALUATION half.
  3. Rogan-Gladen @ the fixed 0.475 threshold from a prior task.
     ** DISCLOSURE, verified before running anything **: 0.475 was
     derived in scripts/experiment5_threshold_calibration.py using the
     ENTIRE 1,652-image validation set (no held-out portion) via an
     exact sweep over all of that data's own predicted probabilities.
     It is therefore NOT independent of whichever half plays
     "evaluation" below -- that half's data already informed this exact
     threshold value when it was originally derived. Reported for
     completeness, but never treated as a clean independent result.
  4. Saerens et al. (2002) EM-based quantification adjustment ("EMQ"),
     fit on the calibration half, applied to the evaluation half.

Cross-fitting: validation is split into two group-aware, stratified
halves (A, B). Each method is run in BOTH directions (A=calib/B=eval,
then B=calib/A=eval) and both directions' results are reported, plus
their average -- not just one direction.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.classifier_metrics import compute_metrics_at_threshold  # noqa: E402

VAL_PRED_CSV = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/threshold_calibration_analysis/val_predictions_selected_model.csv"
FIXED_THRESHOLD_0475 = 0.4753139019012451  # from experiment5_threshold_calibration.py, re-used verbatim, NOT re-derived
OUT_DIR = PROJECT_ROOT / "experiments/prevalence_estimation/cross_fit_method_comparison"
SEED = 42


def rogan_gladen(apparent_prevalence: float, se: float, sp: float):
    denom = se + sp - 1.0
    if denom == 0:
        return float("nan"), denom
    return (apparent_prevalence + sp - 1.0) / denom, denom


def youden_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Exact sweep over all distinct predicted probabilities (same
    convention as scripts/experiment5_threshold_calibration.py), picking
    the threshold that maximizes Se+Sp-1 (Youden's J)."""
    candidates = np.unique(y_prob)
    best_t, best_j = 0.5, -1.0
    for t in candidates:
        m = compute_metrics_at_threshold(y_true, y_prob, threshold=float(t))
        j = m.recall + m.specificity - 1.0
        if j > best_j:
            best_j, best_t = j, float(t)
    return best_t


def saerens_em_adjustment(target_probs: np.ndarray, pi_train: float, max_iter: int = 200, tol: float = 1e-8):
    """Saerens, Latinne & Decaestecker (2002) EM quantification adjustment.

    ASSUMPTIONS (documented explicitly, per instruction):
      - "Prior probability shift" / label shift: the class-conditional
        feature distributions P(x|y) are assumed IDENTICAL between the
        calibration half and the evaluation half; only the class PRIOR
        P(y) is assumed to differ.
      - `target_probs` (the classifier's raw P(y=1|x) on evaluation-half
        samples) are treated as valid Bayes posteriors calibrated to the
        reference prior `pi_train` -- here, the calibration half's own
        EMPIRICAL class prevalence (not the original full training set's
        prior, which this post-hoc analysis has no separate access to;
        this is the standard practical substitution made when only a
        labeled reference/calibration sample, not the original training
        set, is available).
      - Convergence is not guaranteed in general; this run enforces a
        hard iteration cap and reports whether convergence (|delta|<tol)
        was actually reached.
    """
    pi_t = float(pi_train)
    pi_train = float(np.clip(pi_train, 1e-6, 1 - 1e-6))
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        num = (pi_t / pi_train) * target_probs
        den = num + ((1 - pi_t) / (1 - pi_train)) * (1 - target_probs)
        den = np.clip(den, 1e-12, None)
        adjusted = num / den
        pi_t_new = float(adjusted.mean())
        if abs(pi_t_new - pi_t) < tol:
            pi_t = pi_t_new
            converged = True
            break
        pi_t = pi_t_new
    return pi_t, converged, n_iter


def group_stratified_half_split(df: pd.DataFrame, seed: int):
    """Split df's duplicate groups into two halves, stratified by class,
    group-aware (a group's rows never split across the two halves)."""
    rng = np.random.default_rng(seed)
    group_label = df.groupby("duplicate_group_id")["true_label"].first()
    pos_groups = rng.permutation(group_label[group_label == 1].index.to_numpy())
    neg_groups = rng.permutation(group_label[group_label == 0].index.to_numpy())
    pos_a, pos_b = np.array_split(pos_groups, 2)
    neg_a, neg_b = np.array_split(neg_groups, 2)
    groups_a = set(pos_a.tolist()) | set(neg_a.tolist())
    groups_b = set(pos_b.tolist()) | set(neg_b.tolist())
    half_a = df[df["duplicate_group_id"].isin(groups_a)].reset_index(drop=True)
    half_b = df[df["duplicate_group_id"].isin(groups_b)].reset_index(drop=True)
    return half_a, half_b


def error_block(estimate: float, true_value: float) -> dict:
    signed_rel = (estimate - true_value) / true_value
    return {"estimate": estimate, "true_value": true_value,
            "signed_relative_error": signed_rel, "absolute_relative_error": abs(signed_rel),
            "absolute_percentage_point_error": abs(estimate - true_value),
            "PEA_score": max(0.0, 1.0 - abs(signed_rel))}


def run_one_direction(calib_df: pd.DataFrame, eval_df: pd.DataFrame) -> dict:
    calib_true, calib_prob = calib_df["true_label"].to_numpy(), calib_df["predicted_probability"].to_numpy()
    eval_true, eval_prob = eval_df["true_label"].to_numpy(), eval_df["predicted_probability"].to_numpy()
    eval_true_prevalence = float(eval_true.mean())
    calib_true_prevalence = float(calib_true.mean())

    out = {"calib_n": len(calib_df), "eval_n": len(eval_df),
           "calib_true_prevalence": calib_true_prevalence, "eval_true_prevalence": eval_true_prevalence}

    # Method 1: RG @ 0.5
    m1_calib = compute_metrics_at_threshold(calib_true, calib_prob, threshold=0.5)
    se1, sp1 = m1_calib.recall, m1_calib.specificity
    ap1 = float((eval_prob >= 0.5).mean())
    rg1, j1 = rogan_gladen(ap1, se1, sp1)
    out["method1_rg_0.5"] = {"se": se1, "sp": sp1, "J": j1, "apparent_prevalence": ap1,
                              **error_block(rg1, eval_true_prevalence)}

    # Method 2: RG @ Youden-optimal threshold (found on calib ONLY)
    t_opt = youden_optimal_threshold(calib_true, calib_prob)
    m2_calib = compute_metrics_at_threshold(calib_true, calib_prob, threshold=t_opt)
    se2, sp2 = m2_calib.recall, m2_calib.specificity
    ap2 = float((eval_prob >= t_opt).mean())
    rg2, j2 = rogan_gladen(ap2, se2, sp2)
    out["method2_rg_youden_optimal"] = {"threshold_found_on_calib": t_opt, "se": se2, "sp": sp2, "J": j2,
                                         "apparent_prevalence": ap2, **error_block(rg2, eval_true_prevalence)}

    # Method 3: RG @ fixed 0.475 -- NOT independent, disclosed
    m3_calib = compute_metrics_at_threshold(calib_true, calib_prob, threshold=FIXED_THRESHOLD_0475)
    se3, sp3 = m3_calib.recall, m3_calib.specificity
    ap3 = float((eval_prob >= FIXED_THRESHOLD_0475).mean())
    rg3, j3 = rogan_gladen(ap3, se3, sp3)
    out["method3_rg_0.475_NOT_INDEPENDENT"] = {"threshold": FIXED_THRESHOLD_0475, "se": se3, "sp": sp3, "J": j3,
                                                "apparent_prevalence": ap3, **error_block(rg3, eval_true_prevalence),
                                                "independence_warning": "This threshold was derived from the FULL "
                                                "validation set (including this eval half) in a prior task -- "
                                                "result is NOT independent, shown for completeness only."}

    # Method 4: Saerens EM, fit prior from calib, applied to eval's raw probs
    pi_t, converged, n_iter = saerens_em_adjustment(eval_prob, pi_train=calib_true_prevalence)
    out["method4_saerens_em"] = {"pi_train_calib_prevalence": calib_true_prevalence, "converged": converged,
                                  "n_iterations": n_iter, **error_block(pi_t, eval_true_prevalence)}
    return out


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    val_df = pd.read_csv(VAL_PRED_CSV)
    print(f"Loaded validation predictions: n={len(val_df)}. Test set NOT loaded.")

    half_a, half_b = group_stratified_half_split(val_df, SEED)
    print(f"Group-aware stratified split: Half A n={len(half_a)} (pos={int(half_a.true_label.sum())}), "
          f"Half B n={len(half_b)} (pos={int(half_b.true_label.sum())})")

    direction_1 = run_one_direction(half_a, half_b)  # A=calib, B=eval
    direction_2 = run_one_direction(half_b, half_a)  # B=calib, A=eval

    method_keys = ["method1_rg_0.5", "method2_rg_youden_optimal", "method3_rg_0.475_NOT_INDEPENDENT", "method4_saerens_em"]
    summary = {}
    print(f"\n{'Method':<38} {'Dir A->B signed%':>18} {'Dir B->A signed%':>18} {'Average signed%':>18}")
    for key in method_keys:
        s1 = direction_1[key]["signed_relative_error"] * 100
        s2 = direction_2[key]["signed_relative_error"] * 100
        avg = (s1 + s2) / 2
        print(f"{key:<38} {s1:>17.3f}% {s2:>17.3f}% {avg:>17.3f}%")
        summary[key] = {
            "direction_A_calib_B_eval": direction_1[key], "direction_B_calib_A_eval": direction_2[key],
            "average_signed_relative_error_pct": avg,
            "average_absolute_relative_error_pct": (direction_1[key]["absolute_relative_error"] +
                                                      direction_2[key]["absolute_relative_error"]) / 2 * 100,
            "average_absolute_percentage_point_error": (direction_1[key]["absolute_percentage_point_error"] +
                                                          direction_2[key]["absolute_percentage_point_error"]) / 2,
            "average_PEA": (direction_1[key]["PEA_score"] + direction_2[key]["PEA_score"]) / 2,
        }

    results = {
        "note": "Validation-only, group-aware stratified 2-fold cross-fit comparison of 4 prevalence-estimation "
                "methods, fixed in advance. Test set never loaded.",
        "split": {"half_a_n": len(half_a), "half_b_n": len(half_b), "seed": SEED},
        "method3_independence_disclosure": "The 0.475 threshold was derived in scripts/experiment5_threshold_"
                                            "calibration.py using the FULL 1,652-image validation set (verified "
                                            "by reading that script before this analysis began). Its results "
                                            "here are NOT an independent evaluation and are reported for "
                                            "completeness only, never for method selection.",
        "saerens_em_assumptions": saerens_em_adjustment.__doc__,
        "direction_A_calib_B_eval": direction_1, "direction_B_calib_A_eval": direction_2,
        "summary": summary,
    }
    (OUT_DIR / "cross_fit_comparison_metrics.json").write_text(
        json.dumps(results, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else
                    (int(o) if isinstance(o, np.integer) else str(o))))

    print(f"\nOutputs written to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
