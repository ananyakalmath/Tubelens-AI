# TUBELENS — Sample-Level TB Prevalence-Estimation Experiment

**Status: COMPLETE. Pure post-hoc statistical analysis.** No model was loaded, no inference was performed, no checkpoint/threshold/VLM/Grad-CAM was touched. This experiment consumes only already-saved validation and test prediction CSVs from prior official runs. The checkpoint (`outputs/checkpoints/classifier_v2_experiments/swa/hybrid_v2_swa_2point_best_last.pt`) was MD5-verified unchanged (`66976cd6...`) but never loaded into memory.

---

## 0. Methodology

**Primary method — Rogan–Gladen correction**: given a classifier's sensitivity (Se) and specificity (Sp), estimated on an independent labeled sample, the naive "apparent prevalence" (fraction predicted positive) is a biased estimate of the true prevalence in a target population. The correction is:

```
true_prevalence ≈ (apparent_prevalence + Sp − 1) / (Se + Sp − 1)
```

- **Se and Sp were estimated on validation** at the frozen 0.5 threshold (never re-tuned).
- **Apparent prevalence was computed on test**, blind to test labels.
- **Test labels were used only once, at the very end**, to evaluate how close each estimator landed to the known true test prevalence (76/944 = 0.0805) — never for threshold selection or method tuning.

**Secondary methods**: naive Classify-and-Count (no correction), mean temperature-calibrated probability, and mean raw probability — the temperature `T=1.3844` is the value already fit in a prior task (on validation only, to minimize NLL); it was **reused as a fixed external constant here, not re-fit**.

**PEA score — explicitly self-defined for this experiment**, since no such metric exists anywhere else in this project's history:
```
PEA (Prevalence Estimation Accuracy) := max(0, 1 − Absolute Relative Error)
```
This is a bounded [0,1], accuracy-style readout mathematically derived from the absolute relative error reported alongside it — not an independently-motivated statistic, and not an established literature metric. Flagged here so it is never mistaken for one.

**Bootstrap**: validation and test were resampled **independently** (5,000 draws, seed=42), so the resulting confidence interval on the corrected estimate reflects uncertainty from Se, Sp (validation sampling noise) **and** test apparent prevalence (test sampling noise) jointly. Resampling was performed at the **duplicate-group level** (never splitting a group across a draw — validation has 26 multi-member groups, test has 15), stratified by class within each split.

---

## 1. Validation-derived operating characteristics

| | Value |
|---|---|
| Validation n | 1,652 |
| Validation true prevalence | 0.0799 |
| Sensitivity (Se) at threshold 0.5 | **0.9545** |
| Specificity (Sp) at threshold 0.5 | **0.9895** |
| Rogan–Gladen denominator J = Se+Sp−1 | **0.9440** |
| Instability flag (|J| < 0.10) | **Not flagged** — J is far from zero, so the correction is numerically stable |

---

## 2. Test-set prevalence estimates (test labels used only for the final comparison below)

| Method | Estimate | 95% Bootstrap CI | Signed Rel. Error | Abs. Rel. Error | Abs. pp Error | PEA |
|---|---|---|---|---|---|---|
| Naive (Classify-and-Count) | 0.0869 | [0.0793, 0.0947] | +0.0789 | 0.0789 | 0.0064 | 0.9211 |
| **Rogan–Gladen (clipped)** | **0.0809** | **[0.0710, 0.0911]** | **+0.0044** | **0.0044** | **0.0004** | **0.9956** |
| Rogan–Gladen (raw, unbounded) | 0.0809 | — | +0.0044 | 0.0044 | 0.0004 | 0.9956 |
| Mean calibrated probability | 0.0912 | [0.0845, 0.0984] | +0.1333 | 0.1333 | 0.0107 | 0.8667 |
| Mean raw probability | 0.0893 | [0.0823, 0.0965] | +0.1086 | 0.1086 | 0.0087 | 0.8914 |

**Known true test prevalence (used only here): 0.0805 (76/944).**

**The Rogan–Gladen raw and clipped estimates are identical (0.0809)** — the raw estimate never left [0,1] for the point estimate, and **0.0% of the 5,000 bootstrap draws fell outside [0,1]** either (see `bootstrap_RG_histogram.png`). No clipping artifact is hiding anything here.

---

## 3. Finding: Rogan–Gladen substantially outperforms both naive counting and calibrated-probability-averaging

Ranked by PEA: **Rogan–Gladen (0.9956) > Naive (0.9211) > Mean raw probability (0.8914) > Mean calibrated probability (0.8667)**.

This is not a close result — Rogan–Gladen's absolute percentage-point error (0.04 pp) is roughly **18x smaller** than naive counting's (0.64 pp) and **30x smaller** than the calibrated-probability method's (1.07 pp). The correction, grounded in validation-measured Se/Sp, meaningfully removes the bias that naive counting carries from the classifier's imperfect specificity.

---

## 4. Is temperature-scaled probability suitable for prevalence estimation? **No — verified directly, not assumed.**

Two independent lines of evidence, both pointing the same direction:

**(a) Direct empirical test (the one that actually matters here):** mean calibrated probability is the **worst** of the four estimators tested (PEA 0.8667), and is *worse* than simply using the mean **raw, uncalibrated** probability (PEA 0.8914). Calibration did not help — it mildly hurt.

**(b) Calibration-transfer check:** temperature scaling was fit on validation to minimize per-sample NLL, improving validation's ECE (0.0099→0.0091) and Brier score (0.0101→0.0099) there. On test, calibration still helps slightly in the same ECE/Brier sense (ECE 0.0132→0.0122; Brier 0.0126→0.0121) — calibration *is* transferring in the per-sample reliability-diagram sense. **But this is a different property from prevalence accuracy.** ECE measures the average *absolute* miscalibration per probability bin; a population-level mean (what a prevalence estimate needs) is sensitive to the *signed*, aggregate bias across the whole distribution, which ECE does not directly constrain. This experiment's direct result shows those two notions of "calibration" diverge here: the model can be reasonably well per-sample-calibrated (low ECE) while its raw mean probability still over-estimates population prevalence, and temperature scaling — tuned for the former — does not fix, and slightly worsens, the latter.

**Conclusion: do not use mean calibrated probability as a prevalence estimator for this model.** Rogan–Gladen, which uses the classifier only as a binary decision rule plus known Se/Sp, is the defensible choice here.

---

## 5. Validation-set context (in-sample, not a genuine test of the method)

Val true prevalence 0.0799 vs. val apparent (naive) prevalence 0.0860 — val's own naive estimate is already biased upward by ~0.006, for the same reason as test's naive estimate (imperfect specificity inflates apparent-positive rate when specificity < 1 and the negative class is large). Rogan–Gladen was **not** applied to validation using its own Se/Sp, since that would be circular (the correction parameters and the data being corrected would be the same sample) — this context is shown only to illustrate that the naive bias direction is consistent across both splits, not as an independent validation of the method.

---

## 6. Output Files

All under `experiments/prevalence_estimation/`:

| File | Contents |
|---|---|
| `prevalence_estimation_report.md` / `.pdf` | This report |
| `prevalence_estimation_metrics.json` | Full point estimates, bootstrap CIs, error metrics, PEA, calibration-transfer diagnostics |
| `bootstrap_distributions.csv` | All 5,000 raw per-draw bootstrap values (Se, Sp, J, apparent prevalence, RG raw/clipped, mean calibrated/raw probability) — full reproducibility |
| `prevalence_comparison_plot.png` | Bar chart: naive vs. Rogan–Gladen vs. mean calibrated probability vs. true prevalence, with 95% CI error bars |
| `bootstrap_RG_histogram.png` | Distribution of the raw (unbounded) Rogan–Gladen estimate across all 5,000 bootstrap draws, with [0,1] bounds and true prevalence marked |
| `calibration_transfer_comparison.png` | ECE/Brier, raw vs. calibrated, validation vs. test, side by side |

Checkpoint, test labels, and all prior evaluation/VLM/Grad-CAM results were read where needed (checkpoint hash only) and otherwise left completely untouched.
