#!/usr/bin/env python3
"""
TUBELENS sample-level TB prevalence-estimation experiment.

Pure post-hoc STATISTICAL analysis on already-saved validation and test
prediction CSVs from the frozen Hybrid CNN-Tiny ViT V2 + 2-point SWA
checkpoint. NO model is loaded, NO inference is performed, NO VLM/Grad-
CAM code is touched, NO checkpoint/threshold/architecture is modified.
The checkpoint file is only MD5-verified (read-only hash) for provenance.

Primary method: Rogan-Gladen prevalence correction, using sensitivity/
specificity estimated on VALIDATION at the frozen 0.5 threshold, applied
to the TEST set's apparent (naive) prevalence. Test labels are used ONLY
at the final-evaluation step (comparing the blind estimate to the known
true test prevalence), never for threshold selection or method tuning.

Secondary methods: naive Classify-and-Count, and mean temperature-
calibrated predicted probability (reusing the ALREADY-FITTED temperature
T from the earlier threshold_calibration_analysis task -- T is treated
as a fixed, frozen external parameter here, not re-fit).

Bootstrap: validation and test are resampled INDEPENDENTLY (so the
resulting CI on the corrected estimate reflects uncertainty in Se, Sp,
AND test apparent prevalence jointly), at the DUPLICATE-GROUP level
(never splitting a group across a resample), stratified by class within
each split.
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

SELECTED_CKPT = PROJECT_ROOT / "outputs/checkpoints/classifier_v2_experiments/swa/hybrid_v2_swa_2point_best_last.pt"
EXPECTED_CKPT_MD5 = "66976cd63e4d2cd5894c693fff841e3b"
VAL_PRED_CSV = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/threshold_calibration_analysis/val_predictions_selected_model.csv"
TEST_PRED_CSV = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/final_evaluation_swa_model/test_predictions.csv"
CALIBRATION_JSON = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/threshold_calibration_analysis/threshold_calibration_metrics.json"

OUT_DIR = PROJECT_ROOT / "experiments/prevalence_estimation"
THRESHOLD = 0.5
N_BOOTSTRAP = 5000
SEED = 42
J_INSTABILITY_FLAG_THRESHOLD = 0.10  # flag Rogan-Gladen denominator |Se+Sp-1| below this as potentially unstable
KNOWN_TEST_PREVALENCE = 76 / 944  # used ONLY for final evaluation, per instruction


def md5_of(path: Path) -> str:
    import hashlib
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def logit(p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def temperature_scale(raw_prob: np.ndarray, T: float) -> np.ndarray:
    return sigmoid(logit(raw_prob) / T)


def rogan_gladen(apparent_prevalence: float, se: float, sp: float):
    """Returns (raw_unbounded_estimate, denominator_J). Does NOT clip."""
    denom = se + sp - 1.0
    if denom == 0:
        return float("nan"), denom
    raw = (apparent_prevalence + sp - 1.0) / denom
    return raw, denom


def expected_calibration_error(y_true, y_prob, n_bins=10):
    bins = np.linspace(0, 1, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1])
    ece = 0.0
    for b in range(n_bins):
        mask = bin_ids == b
        if mask.sum() == 0:
            continue
        ece += (mask.sum() / len(y_true)) * abs(y_prob[mask].mean() - y_true[mask].mean())
    return float(ece)


def brier_score(y_true, y_prob):
    return float(np.mean((y_prob - y_true) ** 2))


def group_stratified_resample_indices(df: pd.DataFrame, rng: np.random.Generator) -> np.ndarray:
    """Resample DUPLICATE GROUPS (not individual rows) with replacement,
    separately within the positive-class and negative-class strata,
    drawing the same NUMBER OF GROUPS per stratum as present in the
    original data. Returns row-index positions (into df, 0-based) for the
    resampled sample -- a sampled group's row count is preserved in full
    (all its member images included together)."""
    group_label = df.groupby("duplicate_group_id")["true_label"].first()
    pos_groups = group_label[group_label == 1].index.to_numpy()
    neg_groups = group_label[group_label == 0].index.to_numpy()
    chosen_pos = rng.choice(pos_groups, size=len(pos_groups), replace=True)
    chosen_neg = rng.choice(neg_groups, size=len(neg_groups), replace=True)
    chosen_groups = np.concatenate([chosen_pos, chosen_neg])

    # Build index lists per group once, then concatenate per draw (with repeats as needed).
    group_to_positions = df.groupby("duplicate_group_id").indices  # dict: group_id -> array of positions
    out_positions = []
    for g in chosen_groups:
        out_positions.extend(group_to_positions[g].tolist())
    return np.array(out_positions, dtype=int)


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- Provenance: verify checkpoint unchanged (read-only hash, NOT loaded) ----
    ckpt_md5 = md5_of(SELECTED_CKPT)
    if ckpt_md5 != EXPECTED_CKPT_MD5:
        print(f"STOPPED: checkpoint MD5 mismatch ({ckpt_md5} != {EXPECTED_CKPT_MD5}).", file=sys.stderr)
        return 1
    print(f"Checkpoint verified unchanged (MD5={ckpt_md5}); NOT loaded, NOT used for inference in this experiment.")

    # ---- Load existing, already-computed predictions ----
    val_df = pd.read_csv(VAL_PRED_CSV)
    test_df = pd.read_csv(TEST_PRED_CSV)
    calib = json.loads(CALIBRATION_JSON.read_text())
    T = float(calib["temperature_scaling"]["fitted_temperature"])
    print(f"Loaded val predictions (n={len(val_df)}), test predictions (n={len(test_df)}), "
          f"fixed temperature T={T:.6f} (reused from prior task, NOT re-fit here).")

    val_true = val_df["true_label"].to_numpy()
    val_raw_prob = val_df["predicted_probability"].to_numpy()
    val_calib_prob = val_df["predicted_probability_calibrated_T"].to_numpy()
    test_true = test_df["true_label"].to_numpy()
    test_raw_prob = test_df["predicted_probability"].to_numpy()
    test_calib_prob = temperature_scale(test_raw_prob, T)  # computed via the fixed T, not new inference

    # Sanity: recompute val calibrated prob the same way and compare to saved column.
    val_calib_recomputed = temperature_scale(val_raw_prob, T)
    max_diff = float(np.max(np.abs(val_calib_recomputed - val_calib_prob)))
    print(f"Sanity check: recomputed val calibrated probabilities vs. saved column, max diff = {max_diff:.2e}")

    # ================================================================
    # Point estimates
    # ================================================================
    m_val = compute_metrics_at_threshold(val_true, val_raw_prob, threshold=THRESHOLD)
    se_val, sp_val = m_val.recall, m_val.specificity
    J, _ = se_val + sp_val - 1.0, None

    val_true_prevalence = float(val_true.mean())
    val_apparent_prevalence = float((val_raw_prob >= THRESHOLD).mean())  # in-sample, context only

    test_apparent_prevalence = float((test_raw_prob >= THRESHOLD).mean())  # naive Classify-and-Count
    rg_raw, rg_denom = rogan_gladen(test_apparent_prevalence, se_val, sp_val)
    rg_clipped = float(np.clip(rg_raw, 0.0, 1.0))
    mean_calib_prob_test = float(test_calib_prob.mean())
    mean_raw_prob_test = float(test_raw_prob.mean())

    j_unstable = abs(rg_denom) < J_INSTABILITY_FLAG_THRESHOLD

    # ================================================================
    # Calibration-transfer check (val vs test) -- does NOT assume transfer
    # ================================================================
    val_ece_raw = expected_calibration_error(val_true, val_raw_prob)
    val_ece_calib = expected_calibration_error(val_true, val_calib_prob)
    test_ece_raw = expected_calibration_error(test_true, test_raw_prob)
    test_ece_calib = expected_calibration_error(test_true, test_calib_prob)
    val_brier_raw, val_brier_calib = brier_score(val_true, val_raw_prob), brier_score(val_true, val_calib_prob)
    test_brier_raw, test_brier_calib = brier_score(test_true, test_raw_prob), brier_score(test_true, test_calib_prob)

    calibration_transfer_degraded = test_ece_calib > val_ece_calib * 1.5  # heuristic flag, documented below

    # ================================================================
    # Bootstrap: val and test resampled INDEPENDENTLY, group-aware, stratified
    # ================================================================
    rng = np.random.default_rng(SEED)
    boot = {"se": [], "sp": [], "j": [], "ap_test": [], "rg_raw": [], "rg_clipped": [],
            "mean_calib_prob": [], "mean_raw_prob": [], "val_ap": []}

    for _ in range(N_BOOTSTRAP):
        val_idx = group_stratified_resample_indices(val_df, rng)
        test_idx = group_stratified_resample_indices(test_df, rng)

        vb_true, vb_prob = val_true[val_idx], val_raw_prob[val_idx]
        mb = compute_metrics_at_threshold(vb_true, vb_prob, threshold=THRESHOLD)
        se_b, sp_b = mb.recall, mb.specificity

        tb_true, tb_raw = test_true[test_idx], test_raw_prob[test_idx]
        tb_calib = test_calib_prob[test_idx]
        ap_b = float((tb_raw >= THRESHOLD).mean())
        rg_b_raw, j_b = rogan_gladen(ap_b, se_b, sp_b)

        boot["se"].append(se_b); boot["sp"].append(sp_b); boot["j"].append(j_b)
        boot["ap_test"].append(ap_b)
        boot["rg_raw"].append(rg_b_raw)
        boot["rg_clipped"].append(float(np.clip(rg_b_raw, 0.0, 1.0)) if np.isfinite(rg_b_raw) else float("nan"))
        boot["mean_calib_prob"].append(float(tb_calib.mean()))
        boot["mean_raw_prob"].append(float(tb_raw.mean()))
        boot["val_ap"].append(float((vb_prob >= THRESHOLD).mean()))

    boot = {k: np.array(v) for k, v in boot.items()}
    frac_rg_raw_out_of_bounds = float(np.mean((boot["rg_raw"] < 0) | (boot["rg_raw"] > 1) | ~np.isfinite(boot["rg_raw"])))

    def ci(arr):
        finite = arr[np.isfinite(arr)]
        return [float(np.percentile(finite, 2.5)), float(np.percentile(finite, 97.5))] if len(finite) else [None, None]

    cis = {k: ci(v) for k, v in boot.items()}

    # ================================================================
    # Error metrics vs. KNOWN TEST PREVALENCE (used ONLY here, for final evaluation)
    # ================================================================
    def error_block(estimate):
        signed_rel = (estimate - KNOWN_TEST_PREVALENCE) / KNOWN_TEST_PREVALENCE
        abs_rel = abs(signed_rel)
        abs_pp = abs(estimate - KNOWN_TEST_PREVALENCE)
        pea = max(0.0, 1.0 - abs_rel)
        return {"estimate": estimate, "signed_relative_error": signed_rel, "absolute_relative_error": abs_rel,
                "absolute_percentage_point_error": abs_pp, "PEA_score": pea}

    errors = {
        "naive_classify_and_count": error_block(test_apparent_prevalence),
        "rogan_gladen_clipped": error_block(rg_clipped),
        "rogan_gladen_raw_unbounded": error_block(rg_raw) if np.isfinite(rg_raw) else None,
        "mean_calibrated_probability": error_block(mean_calib_prob_test),
        "mean_raw_probability": error_block(mean_raw_prob_test),
    }

    # ================================================================
    # Save outputs
    # ================================================================
    results = {
        "method_note": "Pure post-hoc statistical analysis on already-saved prediction CSVs. No model loaded, "
                        "no inference performed, no checkpoint/threshold/VLM/Grad-CAM modification.",
        "checkpoint_reference_only": {"path": str(SELECTED_CKPT.relative_to(PROJECT_ROOT)), "md5": ckpt_md5},
        "pea_score_definition": "PEA (Prevalence Estimation Accuracy) := max(0, 1 - Absolute Relative Error). "
                                 "SELF-DEFINED for this experiment (no prior definition exists anywhere in this "
                                 "project); mathematically derived from the absolute relative error reported "
                                 "alongside it, presented as a bounded [0,1] accuracy-style readout, not an "
                                 "independent statistic.",
        "frozen_threshold": THRESHOLD, "known_test_prevalence_used_only_for_final_evaluation": KNOWN_TEST_PREVALENCE,
        "fixed_temperature_T_reused_not_refit": T,
        "validation": {"n": len(val_df), "true_prevalence": val_true_prevalence,
                       "apparent_prevalence_in_sample_context_only": val_apparent_prevalence,
                       "sensitivity_Se": se_val, "specificity_Sp": sp_val},
        "rogan_gladen": {
            "denominator_J_Se_plus_Sp_minus_1": rg_denom,
            "instability_flag": j_unstable,
            "instability_threshold": J_INSTABILITY_FLAG_THRESHOLD,
            "raw_unbounded_estimate": rg_raw, "clipped_estimate_0_1": rg_clipped,
        },
        "point_estimates_test": {
            "naive_classify_and_count_apparent_prevalence": test_apparent_prevalence,
            "rogan_gladen_raw": rg_raw, "rogan_gladen_clipped": rg_clipped,
            "mean_calibrated_probability": mean_calib_prob_test, "mean_raw_probability": mean_raw_prob_test,
        },
        "bootstrap": {
            "method": "Independent resampling of validation and test, at the duplicate-group level "
                      "(groups never split across a resample), stratified by class within each split.",
            "n_bootstrap": N_BOOTSTRAP, "seed": SEED,
            "confidence_intervals_95pct": cis,
            "fraction_of_rg_raw_bootstrap_draws_outside_0_1": frac_rg_raw_out_of_bounds,
        },
        "errors_vs_known_test_prevalence": errors,
        "calibration_transfer_check": {
            "note": "Temperature scaling was fit on VALIDATION ONLY to minimize NLL (confidence calibration, "
                    "measured via reliability/ECE/Brier on validation). This does NOT guarantee the same "
                    "calibration quality holds on a different population (test) -- verified directly below "
                    "rather than assumed.",
            "val_ece_raw": val_ece_raw, "val_ece_calibrated": val_ece_calib,
            "test_ece_raw": test_ece_raw, "test_ece_calibrated": test_ece_calib,
            "val_brier_raw": val_brier_raw, "val_brier_calibrated": val_brier_calib,
            "test_brier_raw": test_brier_raw, "test_brier_calibrated": test_brier_calib,
            "calibration_transfer_degraded_flag": calibration_transfer_degraded,
            "val_calib_column_sanity_check_max_diff": max_diff,
        },
    }
    (OUT_DIR / "prevalence_estimation_metrics.json").write_text(
        json.dumps(results, indent=2, default=lambda o: float(o) if isinstance(o, np.floating) else
                    (int(o) if isinstance(o, np.integer) else str(o))))

    pd.DataFrame(boot).to_csv(OUT_DIR / "bootstrap_distributions.csv", index=False)

    # ---- Plots ----
    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=200)
    labels = ["Naive\n(Classify-and-Count)", "Rogan-Gladen\n(clipped)", "Mean calibrated\nprobability", "TRUE test\nprevalence"]
    values = [test_apparent_prevalence, rg_clipped, mean_calib_prob_test, KNOWN_TEST_PREVALENCE]
    err_lo = [test_apparent_prevalence - cis["ap_test"][0], rg_clipped - cis["rg_clipped"][0],
              mean_calib_prob_test - cis["mean_calib_prob"][0], 0]
    err_hi = [cis["ap_test"][1] - test_apparent_prevalence, cis["rg_clipped"][1] - rg_clipped,
              cis["mean_calib_prob"][1] - mean_calib_prob_test, 0]
    colors = ["tab:gray", "tab:blue", "tab:green", "black"]
    bars = ax.bar(labels, values, color=colors, width=0.55,
                   yerr=[err_lo, err_hi], capsize=5, error_kw={"linewidth": 1.2})
    for bar, v in zip(bars, values):
        ax.annotate(f"{v:.4f}", (bar.get_x() + bar.get_width() / 2, v), ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Estimated prevalence")
    ax.set_title("TB Prevalence Estimation on Test Set\n(Naive vs. Rogan-Gladen vs. Mean Calibrated Probability vs. Truth)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "prevalence_comparison_plot.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 5), dpi=200)
    finite_rg = boot["rg_raw"][np.isfinite(boot["rg_raw"])]
    ax.hist(finite_rg, bins=60, color="tab:blue", alpha=0.8)
    ax.axvline(0, color="red", linestyle="--", linewidth=1, label="0 / 1 bounds")
    ax.axvline(1, color="red", linestyle="--", linewidth=1)
    ax.axvline(KNOWN_TEST_PREVALENCE, color="black", linestyle="-", linewidth=1.5, label="True test prevalence")
    ax.axvline(rg_raw, color="tab:blue", linestyle=":", linewidth=1.5, label="Point estimate (raw, unbounded)")
    ax.set_xlabel("Rogan-Gladen raw (unbounded) prevalence estimate"); ax.set_ylabel("Bootstrap draws")
    ax.set_title(f"Bootstrap Distribution of Raw Rogan-Gladen Estimate\n"
                 f"{frac_rg_raw_out_of_bounds*100:.1f}% of draws fall outside [0,1]", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "bootstrap_RG_histogram.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), dpi=200)
    for ax, (split_name, ece_raw, ece_cal, brier_r, brier_c) in zip(axes, [
        ("Validation", val_ece_raw, val_ece_calib, val_brier_raw, val_brier_calib),
        ("Test", test_ece_raw, test_ece_calib, test_brier_raw, test_brier_calib),
    ]):
        x = np.arange(2)
        ax.bar(x - 0.17, [ece_raw, brier_r], width=0.32, label="Raw", color="tab:gray")
        ax.bar(x + 0.17, [ece_cal, brier_c], width=0.32, label="Calibrated (T fixed from val)", color="tab:orange")
        ax.set_xticks(x); ax.set_xticklabels(["ECE", "Brier"])
        ax.set_title(f"{split_name}", fontsize=10)
        ax.legend(fontsize=7)
    fig.suptitle("Calibration Transfer Check: Validation (fit set) vs. Test (unseen)", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "calibration_transfer_comparison.png", dpi=200)
    plt.close(fig)

    # ---- Print summary ----
    print("\n=== PREVALENCE ESTIMATION RESULTS (TEST SET) ===")
    print(f"Known true test prevalence (used ONLY for final evaluation): {KNOWN_TEST_PREVALENCE:.4f} (76/944)")
    print(f"\nVal Se={se_val:.4f}  Sp={sp_val:.4f}  J (Se+Sp-1)={rg_denom:.4f}  "
          f"{'** FLAGGED UNSTABLE **' if j_unstable else '(stable, well above instability threshold)'}")
    print(f"\n{'Method':<32} {'Estimate':>10} {'95% CI':>22} {'PEA':>8}")
    for name, est in [("Naive (Classify-and-Count)", test_apparent_prevalence),
                       ("Rogan-Gladen (clipped)", rg_clipped),
                       ("Rogan-Gladen (raw, unbounded)", rg_raw),
                       ("Mean calibrated probability", mean_calib_prob_test),
                       ("Mean raw probability", mean_raw_prob_test)]:
        key = {"Naive (Classify-and-Count)": "ap_test", "Rogan-Gladen (clipped)": "rg_clipped",
               "Rogan-Gladen (raw, unbounded)": "rg_raw", "Mean calibrated probability": "mean_calib_prob",
               "Mean raw probability": "mean_raw_prob"}[name]
        c = cis[key]
        eb = error_block(est)
        print(f"{name:<32} {est:>10.4f} [{c[0]:.4f}, {c[1]:.4f}] {eb['PEA_score']:>8.4f}")
    print(f"\nFraction of bootstrap raw RG draws outside [0,1]: {frac_rg_raw_out_of_bounds*100:.2f}%")
    print(f"\nCalibration transfer: val ECE={val_ece_calib:.4f} -> test ECE={test_ece_calib:.4f} "
          f"{'(DEGRADED on test)' if calibration_transfer_degraded else '(holds reasonably well)'}")
    print(f"\nOutputs written to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
