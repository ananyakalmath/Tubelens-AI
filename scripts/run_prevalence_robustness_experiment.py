#!/usr/bin/env python3
"""
TUBELENS -- Prevalence-Estimation Robustness Experiment.

Investigates, for the frozen SWA classifier, under which simulated batch
sizes and positive-prevalence levels each of four prevalence-estimation
methods is reliable, and where it fails. VALIDATION DATA ONLY throughout.

Hard constraints honored (all verified, not assumed):
  - The classifier and its checkpoint are never loaded, let alone modified.
    This script consumes only the already-saved validation prediction CSV
    (experiments/hybrid_cnn_vit_v2_training/threshold_calibration_analysis/
    val_predictions_selected_model.csv).
  - The TEST SET IS NEVER LOADED ANYWHERE IN THIS SCRIPT. The already-reported
    official test result (PR-AUC 0.9738 etc., and the prior frozen-method
    prevalence test result, +0.44% signed error) is a separate, completed,
    one-time evaluation and is not touched, recomputed, or used to select a
    method here. This script's "test" of reliability is entirely internal to
    validation, via simulated batches.
  - Calibration (Se/Sp, Saerens EM's pi_train) is estimated ONCE on a fixed,
    group-aware, class-stratified 20% slice of validation ("calibration
    pool"), held out from the 80% "evaluation pool" that every simulated
    batch is drawn from. No batch's own labels are ever used to compute the
    Se/Sp or pi_train applied to it.
  - Batches are sampled group-aware (duplicate_group_id groups are never
    split across the calibration/evaluation pool boundary, and are sampled
    atomically -- as whole units -- within each simulated batch) and WITHOUT
    replacement within a single batch. Across different repeats/seeds, the
    same evaluation-pool image CAN reappear in a different batch -- this is
    disclosed explicitly as a necessary consequence of a finite, scarce
    (132 positives total in all of validation) image pool, not an attempt to
    manufacture data. No batch is forced to an infeasible size/prevalence by
    duplicating an image within itself; infeasible combinations are reported,
    not constructed.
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

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.classifier_metrics import compute_metrics_at_threshold  # noqa: E402

VAL_PRED_CSV = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/threshold_calibration_analysis/val_predictions_selected_model.csv"
OUT_DIR = PROJECT_ROOT / "experiments/prevalence_estimation/robustness_experiment"
CHECKPOINT_REFERENCE = {
    "path": "outputs/checkpoints/classifier_v2_experiments/swa/hybrid_v2_swa_2point_best_last.pt",
    "md5_expected": "66976cd63e4d2cd5894c693fff841e3b",
}

BASE_SEED = 42
CALIBRATION_FRACTION = 0.20
BATCH_SIZES = [50, 100, 250, 500, 1000]
PREVALENCE_LEVELS = [0.05, 0.10, 0.20, 0.30, 0.50]
N_REPEATS = 500
RELIABLE_PP_THRESHOLD = 0.02     # <= 2 pp mean abs error -> "Reliable"
MARGINAL_PP_THRESHOLD = 0.05     # <= 5 pp -> "Marginal"; above -> "Unreliable"
RELIABLE_REL_THRESHOLD = 0.05    # <= 5% mean abs relative error -> "Reliable"
MARGINAL_REL_THRESHOLD = 0.15    # <= 15% -> "Marginal"; above -> "Unreliable"

METHOD_NAMES = ["classify_and_count", "rogan_gladen", "mean_probability", "saerens_em"]
METHOD_LABELS = {
    "classify_and_count": "Classify-and-Count",
    "rogan_gladen": "Rogan-Gladen",
    "mean_probability": "Mean probability (raw, uncalibrated)",
    "saerens_em": "Saerens EM",
}


# ---------------------------------------------------------------------------
# Reused / adapted methodology primitives (same formulas as prior prevalence
# experiments in this project; adapted here to a parameterized calibration
# fraction and per-batch application rather than a fixed 50/50 cross-fit).
# ---------------------------------------------------------------------------

def rogan_gladen(apparent_prevalence: float, se: float, sp: float):
    denom = se + sp - 1.0
    if denom == 0:
        return float("nan"), denom
    return (apparent_prevalence + sp - 1.0) / denom, denom


def saerens_em_adjustment(target_probs: np.ndarray, pi_train: float, max_iter: int = 200, tol: float = 1e-8):
    """Saerens, Latinne & Decaestecker (2002) EM quantification adjustment.
    ASSUMPTIONS (same as prior cross-fit experiment, reapplied unchanged):
    prior-probability/label shift -- P(x|y) assumed identical between the
    calibration pool and every evaluation batch; only P(y) assumed to
    differ. pi_train is the calibration pool's own empirical prevalence."""
    pi_t = float(pi_train)
    pi_train_c = float(np.clip(pi_train, 1e-6, 1 - 1e-6))
    converged = False
    n_iter = 0
    for n_iter in range(1, max_iter + 1):
        num = (pi_t / pi_train_c) * target_probs
        den = num + ((1 - pi_t) / (1 - pi_train_c)) * (1 - target_probs)
        den = np.clip(den, 1e-12, None)
        adjusted = num / den
        pi_t_new = float(adjusted.mean())
        if abs(pi_t_new - pi_t) < tol:
            pi_t = pi_t_new
            converged = True
            break
        pi_t = pi_t_new
    return pi_t, converged, n_iter


def error_block(estimate: float, true_value: float) -> dict:
    """NOTE: when true_value == 0 (a batch that, by chance, drew zero true
    positives -- possible only in the unconstrained 'natural' condition at
    small batch sizes), relative error is mathematically undefined (division
    by zero) and is reported as NaN, never silently coerced to 0 or any
    other number. Caller aggregation (summarize_repeats) must use NaN-aware
    statistics and report how many repeats were excluded this way."""
    if true_value > 0:
        signed_rel = (estimate - true_value) / true_value
        abs_rel = abs(signed_rel)
        pea = max(0.0, 1.0 - abs_rel)
    else:
        signed_rel = float("nan")
        abs_rel = float("nan")
        pea = float("nan")
    return {
        "estimate": float(estimate),
        "true_value": float(true_value),
        "signed_relative_error": float(signed_rel),
        "absolute_relative_error": float(abs_rel),
        "absolute_percentage_point_error": float(abs(estimate - true_value)),
        "PEA_score": float(pea),
    }


def group_stratified_fractional_split(df: pd.DataFrame, fraction_b: float, seed: int):
    """Split df's duplicate groups into two class-stratified, group-aware
    parts: part A (1-fraction_b) and part B (fraction_b). A group's rows
    never split across the boundary."""
    rng = np.random.default_rng(seed)
    group_label = df.groupby("duplicate_group_id")["true_label"].first()

    def split_group_ids(ids: np.ndarray):
        ids = rng.permutation(ids)
        n_b = max(1, round(len(ids) * fraction_b))
        return ids[n_b:], ids[:n_b]

    pos_a, pos_b = split_group_ids(group_label[group_label == 1].index.to_numpy())
    neg_a, neg_b = split_group_ids(group_label[group_label == 0].index.to_numpy())
    groups_a = set(pos_a.tolist()) | set(neg_a.tolist())
    groups_b = set(pos_b.tolist()) | set(neg_b.tolist())
    part_a = df[df["duplicate_group_id"].isin(groups_a)].reset_index(drop=True)
    part_b = df[df["duplicate_group_id"].isin(groups_b)].reset_index(drop=True)
    return part_a, part_b


def sample_groupwise_quota(pool: pd.DataFrame, n_pos_target: int, n_neg_target: int, rng: np.random.Generator):
    """Sample whole duplicate_group_id groups (atomically) from `pool` until
    at least n_pos_target positive-class images and n_neg_target
    negative-class images are selected, without replacement WITHIN this one
    call. Returns (selected_df, achieved_n_pos, achieved_n_neg). Because
    groups have size 1 or 2, achieved counts may exceed the target by at
    most 1 per class -- never manufactured, always real images, and
    reported as "achieved" vs "target" rather than forced to match exactly.
    """
    groups = pool.groupby("duplicate_group_id")
    group_ids = pool["duplicate_group_id"].unique()
    group_label = groups["true_label"].first()
    pos_ids = rng.permutation(group_ids[group_label.loc[group_ids].to_numpy() == 1])
    neg_ids = rng.permutation(group_ids[group_label.loc[group_ids].to_numpy() == 0])

    def pick(ids_sorted, target):
        chosen, count = [], 0
        for gid in ids_sorted:
            if count >= target:
                break
            chosen.append(gid)
            count += len(groups.get_group(gid))
        return chosen, count

    chosen_pos, achieved_pos = pick(pos_ids, n_pos_target)
    chosen_neg, achieved_neg = pick(neg_ids, n_neg_target)
    selected = pool[pool["duplicate_group_id"].isin(set(chosen_pos) | set(chosen_neg))]
    return selected.reset_index(drop=True), achieved_pos, achieved_neg


def sample_groupwise_natural(pool: pd.DataFrame, n_target: int, rng: np.random.Generator):
    """Unconstrained group-aware random sample of approximately n_target
    images (no prevalence imposed) -- the 'natural prevalence' condition."""
    group_ids = rng.permutation(pool["duplicate_group_id"].unique())
    groups = pool.groupby("duplicate_group_id")
    chosen, count = [], 0
    for gid in group_ids:
        if count >= n_target:
            break
        chosen.append(gid)
        count += len(groups.get_group(gid))
    selected = pool[pool["duplicate_group_id"].isin(set(chosen))]
    return selected.reset_index(drop=True)


def apply_four_methods(batch_df: pd.DataFrame, se: float, sp: float, pi_train_calib: float) -> dict:
    true_label = batch_df["true_label"].to_numpy()
    prob = batch_df["predicted_probability"].to_numpy()
    true_prevalence = float(true_label.mean())

    apparent = float((prob >= 0.5).mean())
    rg_raw, denom_j = rogan_gladen(apparent, se, sp)
    rg_clipped = float(np.clip(rg_raw, 0.0, 1.0))
    mean_prob = float(prob.mean())
    em_est, em_converged, em_iters = saerens_em_adjustment(prob, pi_train=pi_train_calib)

    return {
        "n": len(batch_df), "achieved_n_pos": int(true_label.sum()), "achieved_n_neg": int((1 - true_label).sum()),
        "true_prevalence": true_prevalence,
        "classify_and_count": error_block(apparent, true_prevalence),
        "rogan_gladen": {**error_block(rg_clipped, true_prevalence),
                         "raw_unbounded_estimate": float(rg_raw), "denominator_J": float(denom_j),
                         "instability_flag": bool(abs(denom_j) < 0.10)},
        "mean_probability": error_block(mean_prob, true_prevalence),
        "saerens_em": {**error_block(em_est, true_prevalence), "converged": bool(em_converged), "n_iterations": int(em_iters)},
    }


def summarize_repeats(records: list[dict], method: str) -> dict:
    estimates = np.array([r[method]["estimate"] for r in records])
    signed = np.array([r[method]["signed_relative_error"] for r in records])
    abs_rel = np.array([r[method]["absolute_relative_error"] for r in records])
    pp_err = np.array([r[method]["absolute_percentage_point_error"] for r in records])
    pea = np.array([r[method]["PEA_score"] for r in records])
    true_vals = np.array([r[method]["true_value"] for r in records])

    n_undefined = int(np.sum(true_vals == 0))  # batches that, by chance, drew zero true positives
    # relative-error-based quantities (signed, abs_rel, pea) are NaN for those repeats by
    # construction (division by zero is undefined, never coerced to 0) -- use NaN-aware
    # aggregation and report how many repeats were excluded, rather than silently biasing the mean.

    def ci95_nan(arr):
        valid = arr[~np.isnan(arr)]
        if len(valid) == 0:
            return [float("nan"), float("nan")]
        return [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))]

    mean_pp = float(np.mean(pp_err))  # pp error is always defined (no division), no NaNs possible here
    if mean_pp <= RELIABLE_PP_THRESHOLD:
        reliability = "Reliable"
    elif mean_pp <= MARGINAL_PP_THRESHOLD:
        reliability = "Marginal"
    else:
        reliability = "Unreliable"

    mean_rel = float(np.nanmean(abs_rel)) if n_undefined < len(abs_rel) else float("nan")
    if np.isnan(mean_rel):
        reliability_relative = "Undefined (all repeats had zero true positives in this batch)"
    elif mean_rel <= RELIABLE_REL_THRESHOLD:
        reliability_relative = "Reliable"
    elif mean_rel <= MARGINAL_REL_THRESHOLD:
        reliability_relative = "Marginal"
    else:
        reliability_relative = "Unreliable"

    extra = {}
    if method == "rogan_gladen":
        instability_rate = float(np.mean([r[method]["instability_flag"] for r in records]))
        extra["rg_denominator_instability_rate_across_repeats"] = instability_rate
    if method == "saerens_em":
        extra["em_convergence_rate_across_repeats"] = float(np.mean([r[method]["converged"] for r in records]))

    return {
        "n_repeats": len(records),
        "n_repeats_with_zero_true_positives_excluded_from_relative_metrics": n_undefined,
        "mean_true_prevalence_realized": float(np.mean(true_vals)),
        "std_true_prevalence_realized": float(np.std(true_vals)),
        "mean_estimate": float(np.mean(estimates)), "std_estimate": float(np.std(estimates)),
        "ci95_estimate": ci95_nan(estimates),
        "mean_signed_relative_error": float(np.nanmean(signed)) if n_undefined < len(signed) else float("nan"),
        "std_signed_relative_error": float(np.nanstd(signed)) if n_undefined < len(signed) else float("nan"),
        "ci95_signed_relative_error": ci95_nan(signed),
        "mean_absolute_relative_error": mean_rel,
        "std_absolute_relative_error": float(np.nanstd(abs_rel)) if n_undefined < len(abs_rel) else float("nan"),
        "ci95_absolute_relative_error": ci95_nan(abs_rel),
        "mean_absolute_percentage_point_error": mean_pp, "std_absolute_percentage_point_error": float(np.std(pp_err)),
        "ci95_absolute_percentage_point_error": ci95_nan(pp_err),
        "mean_PEA": float(np.nanmean(pea)) if n_undefined < len(pea) else float("nan"),
        "std_PEA": float(np.nanstd(pea)) if n_undefined < len(pea) else float("nan"),
        "reliability_classification_pp": reliability,
        "reliability_classification_relative": reliability_relative,
        "reliability_note": "Two classifications are reported because they diverge at low prevalence: "
                             "'_pp' uses mean absolute percentage-point error "
                             f"(<= {RELIABLE_PP_THRESHOLD*100:.0f}pp Reliable / <= {MARGINAL_PP_THRESHOLD*100:.0f}pp Marginal), "
                             "which is small by construction at low prevalence (floor effect -- a few points of "
                             "bias looks tiny in absolute pp terms when true prevalence itself is only 5-10%); "
                             "'_relative' uses mean absolute RELATIVE error "
                             f"(<= {RELIABLE_REL_THRESHOLD*100:.0f}% Reliable / <= {MARGINAL_REL_THRESHOLD*100:.0f}% Marginal), "
                             "which correctly captures that the SAME pp error represents a much larger fractional "
                             "distortion of a low true prevalence. The relative classification is used as the "
                             "primary basis for this experiment's headline reliability conclusion.",
        **extra,
    }


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    val_df = pd.read_csv(VAL_PRED_CSV)
    print(f"Loaded validation predictions ONLY: n={len(val_df)} (pos={int(val_df.true_label.sum())}). "
          f"Test set is not loaded anywhere in this script.")

    eval_pool, calib_pool = group_stratified_fractional_split(val_df, CALIBRATION_FRACTION, BASE_SEED)
    calib_pos, calib_neg = int(calib_pool.true_label.sum()), int((1 - calib_pool.true_label).sum())
    eval_pos, eval_neg = int(eval_pool.true_label.sum()), int((1 - eval_pool.true_label).sum())
    print(f"Fixed group-aware stratified split (seed={BASE_SEED}, calib fraction={CALIBRATION_FRACTION}):")
    print(f"  Calibration pool: n={len(calib_pool)} (pos={calib_pos}, neg={calib_neg}) -- used ONLY to fix Se/Sp and pi_train")
    print(f"  Evaluation pool:  n={len(eval_pool)} (pos={eval_pos}, neg={eval_neg}) -- ALL simulated batches drawn from here")

    calib_true = calib_pool["true_label"].to_numpy()
    calib_prob = calib_pool["predicted_probability"].to_numpy()
    calib_metrics = compute_metrics_at_threshold(calib_true, calib_prob, threshold=0.5)
    se, sp = float(calib_metrics.recall), float(calib_metrics.specificity)
    pi_train_calib = float(calib_true.mean())

    def binom_ci(k, n):
        if n == 0:
            return [float("nan"), float("nan")]
        p = k / n
        half = 1.96 * np.sqrt(p * (1 - p) / n)
        return [max(0.0, p - half), min(1.0, p + half)]

    tp = int(calib_metrics.tp); fn = int(calib_metrics.fn); tn = int(calib_metrics.tn); fp = int(calib_metrics.fp)
    calibration_summary = {
        "n": len(calib_pool), "n_pos": calib_pos, "n_neg": calib_neg,
        "sensitivity_Se": se, "se_wald_95ci": binom_ci(tp, tp + fn),
        "specificity_Sp": sp, "sp_wald_95ci": binom_ci(tn, tn + fp),
        "rogan_gladen_denominator_J": se + sp - 1.0,
        "pi_train_calibration_prevalence": pi_train_calib,
        "note": "Se/Sp (for Rogan-Gladen) and pi_train (for Saerens EM) are fixed ONCE here, from this "
                "calibration pool only, and reused unchanged for every single simulated batch below. No "
                "batch's own labels ever inform these parameters (requirement: independent calibration/evaluation data).",
    }
    print(f"  Calibration Se={se:.4f} (95% CI {calibration_summary['se_wald_95ci']}), "
          f"Sp={sp:.4f} (95% CI {calibration_summary['sp_wald_95ci']}), J={se+sp-1:.4f}")

    # ------------------------------------------------------------------
    # Simulated-prevalence grid
    # ------------------------------------------------------------------
    grid_results = {}
    per_batch_rows = []
    feasibility_log = []

    for batch_size in BATCH_SIZES:
        for prevalence in PREVALENCE_LEVELS:
            key = f"batch{batch_size}_prev{int(round(prevalence * 100))}pct"
            n_pos_target = round(batch_size * prevalence)
            n_neg_target = batch_size - n_pos_target
            feasible = (n_pos_target <= eval_pos) and (n_neg_target <= eval_neg)
            if not feasible:
                reason = []
                if n_pos_target > eval_pos:
                    reason.append(f"needs {n_pos_target} positive images but evaluation pool has only {eval_pos}")
                if n_neg_target > eval_neg:
                    reason.append(f"needs {n_neg_target} negative images but evaluation pool has only {eval_neg}")
                feasibility_log.append({"config": key, "batch_size": batch_size, "prevalence_target": prevalence,
                                         "feasible": False, "reason": "; ".join(reason)})
                print(f"  [INFEASIBLE] {key}: {'; '.join(reason)} -- reporting as a limitation, not sampling.")
                grid_results[key] = {"feasible": False, "reason": "; ".join(reason),
                                      "batch_size": batch_size, "prevalence_target": prevalence}
                continue

            feasibility_log.append({"config": key, "batch_size": batch_size, "prevalence_target": prevalence,
                                     "feasible": True, "reason": ""})
            records = []
            for r in range(N_REPEATS):
                rng = np.random.default_rng(BASE_SEED * 1_000_003 + hash(key) % 1_000_000 + r)
                batch, achieved_pos, achieved_neg = sample_groupwise_quota(eval_pool, n_pos_target, n_neg_target, rng)
                records.append(apply_four_methods(batch, se, sp, pi_train_calib))

            method_summaries = {m: summarize_repeats(records, m) for m in METHOD_NAMES}
            grid_results[key] = {
                "feasible": True, "batch_size": batch_size, "prevalence_target": prevalence,
                "n_pos_target": n_pos_target, "n_neg_target": n_neg_target,
                "mean_achieved_n_pos": float(np.mean([r["achieved_n_pos"] for r in records])),
                "mean_achieved_n_neg": float(np.mean([r["achieved_n_neg"] for r in records])),
                "methods": method_summaries,
            }
            for m in METHOD_NAMES:
                s = method_summaries[m]
                per_batch_rows.append({
                    "condition_type": "simulated", "batch_size": batch_size, "prevalence_target": prevalence,
                    "method": METHOD_LABELS[m], "n_repeats": s["n_repeats"],
                    "mean_estimate": s["mean_estimate"], "std_estimate": s["std_estimate"],
                    "mean_true_prevalence_realized": s["mean_true_prevalence_realized"],
                    "mean_signed_relative_error_pct": s["mean_signed_relative_error"] * 100,
                    "mean_absolute_relative_error_pct": s["mean_absolute_relative_error"] * 100,
                    "mean_absolute_pp_error": s["mean_absolute_percentage_point_error"],
                    "ci95_signed_relative_error_pct_low": s["ci95_signed_relative_error"][0] * 100,
                    "ci95_signed_relative_error_pct_high": s["ci95_signed_relative_error"][1] * 100,
                    "mean_PEA": s["mean_PEA"], "reliability_pp": s["reliability_classification_pp"],
                    "reliability_relative": s["reliability_classification_relative"],
                })
            print(f"  [OK] {key}: achieved_pos~{grid_results[key]['mean_achieved_n_pos']:.0f} "
                  f"achieved_neg~{grid_results[key]['mean_achieved_n_neg']:.0f} | "
                  f"RG reliability(relative)={method_summaries['rogan_gladen']['reliability_classification_relative']}")

    # ------------------------------------------------------------------
    # Natural-prevalence condition (no imposed class ratio), kept distinct
    # ------------------------------------------------------------------
    natural_results = {}
    for batch_size in BATCH_SIZES:
        key = f"natural_batch{batch_size}"
        if batch_size > len(eval_pool):
            feasibility_log.append({"config": key, "batch_size": batch_size, "prevalence_target": "natural",
                                     "feasible": False,
                                     "reason": f"needs {batch_size} images but evaluation pool has only {len(eval_pool)}"})
            natural_results[key] = {"feasible": False, "batch_size": batch_size}
            print(f"  [INFEASIBLE] {key}: evaluation pool only has {len(eval_pool)} images.")
            continue
        feasibility_log.append({"config": key, "batch_size": batch_size, "prevalence_target": "natural", "feasible": True, "reason": ""})
        records = []
        for r in range(N_REPEATS):
            rng = np.random.default_rng(BASE_SEED * 7_000_033 + hash(key) % 1_000_000 + r)
            batch = sample_groupwise_natural(eval_pool, batch_size, rng)
            records.append(apply_four_methods(batch, se, sp, pi_train_calib))
        method_summaries = {m: summarize_repeats(records, m) for m in METHOD_NAMES}
        natural_results[key] = {"feasible": True, "batch_size": batch_size, "methods": method_summaries}
        for m in METHOD_NAMES:
            s = method_summaries[m]
            per_batch_rows.append({
                "condition_type": "natural", "batch_size": batch_size, "prevalence_target": "natural (unconstrained)",
                "method": METHOD_LABELS[m], "n_repeats": s["n_repeats"],
                "mean_estimate": s["mean_estimate"], "std_estimate": s["std_estimate"],
                "mean_true_prevalence_realized": s["mean_true_prevalence_realized"],
                "mean_signed_relative_error_pct": s["mean_signed_relative_error"] * 100,
                "mean_absolute_relative_error_pct": s["mean_absolute_relative_error"] * 100,
                "mean_absolute_pp_error": s["mean_absolute_percentage_point_error"],
                "ci95_signed_relative_error_pct_low": s["ci95_signed_relative_error"][0] * 100,
                "ci95_signed_relative_error_pct_high": s["ci95_signed_relative_error"][1] * 100,
                "mean_PEA": s["mean_PEA"], "reliability_pp": s["reliability_classification_pp"],
                    "reliability_relative": s["reliability_classification_relative"],
            })
        print(f"  [OK] {key}: mean realized prevalence={method_summaries['rogan_gladen']['mean_true_prevalence_realized']:.4f}")

    # ------------------------------------------------------------------
    # Save outputs
    # ------------------------------------------------------------------
    full_results = {
        "method_note": "Validation-data-only simulation study. Test set never loaded in this script. Classifier "
                        "and checkpoint never loaded (consumes only already-saved predicted_probability column).",
        "checkpoint_reference_only": CHECKPOINT_REFERENCE,
        "already_reported_official_results_preserved_untouched": {
            "final_test_evaluation": "experiments/hybrid_cnn_vit_v2_training/final_evaluation_swa_model/test_metrics.json (PR-AUC 0.9738, untouched)",
            "frozen_prevalence_method_test_result": "experiments/prevalence_estimation/frozen_method_test_evaluation.json (RG@0.5, signed error +0.443%, untouched)",
            "disclosure": "Neither file was opened or modified by this script. Those results are reused by reference only, as already-completed evaluations, never recomputed or used to select a method here.",
        },
        "design": {
            "base_seed": BASE_SEED, "calibration_fraction": CALIBRATION_FRACTION,
            "batch_sizes": BATCH_SIZES, "prevalence_levels": PREVALENCE_LEVELS, "n_repeats_per_configuration": N_REPEATS,
            "sampling": "Group-aware (duplicate_group_id atomic), without replacement WITHIN a single batch; "
                        "WITH replacement ACROSS different repeats/seeds and across different batch-size/prevalence "
                        "configurations, because the evaluation pool (fixed at 80% group-aware stratified split of "
                        "validation) is finite and positives are scarce (evaluation pool has only "
                        f"{eval_pos} positive images in total). This is disclosed as a limitation, not hidden.",
            "reliability_classification_rule": f"Pre-specified before results were inspected: mean absolute "
                                                f"percentage-point error <= {RELIABLE_PP_THRESHOLD*100:.0f}pp -> "
                                                f"'Reliable'; <= {MARGINAL_PP_THRESHOLD*100:.0f}pp -> 'Marginal'; "
                                                f"above that -> 'Unreliable'.",
            "mean_probability_method_definition": "Mean RAW (uncalibrated) predicted probability. A prior experiment "
                                                   "(experiments/prevalence_estimation/prevalence_estimation_report.md, "
                                                   "section 4) found mean CALIBRATED probability performed worse than "
                                                   "mean raw probability for prevalence estimation on this model; "
                                                   "calibration (temperature scaling) is therefore deliberately not "
                                                   "reintroduced here.",
        },
        "calibration_pool": calibration_summary,
        "evaluation_pool": {"n": len(eval_pool), "n_pos": eval_pos, "n_neg": eval_neg},
        "feasibility_log": feasibility_log,
        "simulated_prevalence_grid": grid_results,
        "natural_prevalence_condition": natural_results,
    }

    (OUT_DIR / "prevalence_robustness_metrics.json").write_text(
        json.dumps(full_results, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else
                    (int(o) if isinstance(o, np.integer) else (bool(o) if isinstance(o, np.bool_) else str(o)))))

    results_df = pd.DataFrame(per_batch_rows)
    results_df.to_csv(OUT_DIR / "prevalence_robustness_results.csv", index=False)

    print(f"\nSaved: {OUT_DIR / 'prevalence_robustness_metrics.json'}")
    print(f"Saved: {OUT_DIR / 'prevalence_robustness_results.csv'} ({len(results_df)} rows)")
    print(f"Feasible simulated configs: {sum(1 for f in feasibility_log if f['feasible'] and f['prevalence_target'] != 'natural')}"
          f"/{len(BATCH_SIZES) * len(PREVALENCE_LEVELS)}; "
          f"infeasible: {sum(1 for f in feasibility_log if not f['feasible'])}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
