# TUBELENS — Prevalence-Estimation Robustness Experiment

**Status: COMPLETE. Validation-data-only simulation study.** No model was loaded, no inference was performed, no checkpoint was modified, and **the test set was never loaded anywhere in this experiment.** The classifier checkpoint (`outputs/checkpoints/classifier_v2_experiments/swa/hybrid_v2_swa_2point_best_last.pt`) was MD5-verified unchanged (`66976cd6...`) before and after this experiment; it was never loaded into memory. The already-reported official final test evaluation (PR-AUC 0.9738) and the already-reported frozen-method prevalence test result (Rogan–Gladen @ 0.5, signed error +0.44%) are **preserved exactly as completed evaluations** and are referenced by name only — neither file was opened, recomputed, or used to select a method in this experiment.

---

## 0. Purpose and scope

TUBELENS's central research contribution is reframed here as **population-level TB-prevalence estimation**, not single-image classification accuracy. This experiment asks a narrower, harder question than the earlier single-point evaluations answered: **under which simulated batch sizes and prevalence levels does each of the four candidate estimators remain reliable, and where does it break down?** This is a robustness/sensitivity study, not a new "best result" to replace anything already reported.

---

## 1. Methodology

### 1.1 Data source and the calibration/evaluation split

All data comes from the already-saved validation prediction CSV (`experiments/hybrid_cnn_vit_v2_training/threshold_calibration_analysis/val_predictions_selected_model.csv`, n=1,652, 132 positive / 1,520 negative). The **test set is not used anywhere in this experiment** — not even for the simulated batches — specifically so that the one already-reported official test result stays a completed, untouched evaluation (per explicit instruction).

Validation was split **once**, via a fixed, group-aware (`duplicate_group_id` never split across the boundary), class-stratified 80/20 partition (seed=42) into:

| Pool | n | Positive | Negative | Role |
|---|---|---|---|---|
| **Calibration pool** | 334 | 26 | 308 | Used **once** to fix Se, Sp (for Rogan–Gladen) and π_train (for Saerens EM). Never resampled per batch. |
| **Evaluation pool** | 1,318 | 106 | 1,212 | Every simulated and natural-prevalence batch in this experiment is drawn from here. |

**Calibration statistics (fixed, reused unchanged for every batch below):**

| | Value | 95% Wald CI |
|---|---|---|
| Sensitivity (Se) @ threshold 0.5 | 0.9231 | [0.821, 1.000] |
| Specificity (Sp) @ threshold 0.5 | 0.9968 | [0.990, 1.000] |
| Rogan–Gladen denominator J = Se+Sp−1 | 0.9198 | — |
| π_train (calibration empirical prevalence, used by Saerens EM) | 0.0778 | — |

**This calibration pool is deliberately small (26 positives).** This is the direct, disclosed consequence of requirement #7 (independent calibration and evaluation data — Se/Sp/π_train must never be derived from the same batch being evaluated) combined with TBX11K's scarce positive class (660 positive images total across the entire train/val/test pool). The wide Se confidence interval (0.821–1.000) is itself a finding, discussed in Section 5.

### 1.2 Group-aware batch sampling

Each simulated batch is built by sampling **whole `duplicate_group_id` groups** (never splitting a group across a batch boundary) from the evaluation pool, **without replacement within a single batch draw**. Groups are selected greedily per class until the target positive/negative count is met; because groups have at most 2 members, the realized batch size can exceed the target by at most 1 image per class (reported as "achieved" vs. "target," never forced to match exactly by fabricating or duplicating an image).

Across **different** repeats (different random seeds) and across different batch-size/prevalence configurations, the same evaluation-pool image **can** reappear in a different simulated batch. This is a disclosed, necessary consequence of drawing many repeated batches (500 per feasible configuration) from a finite pool of only 1,318 images (106 positive) — **not** an attempt to manufacture data. No single batch ever contains a duplicated image, and no infeasible batch was ever forced into existence (see Section 2).

### 1.3 The four methods (fixed in advance, identical formulas to the prior validation/test experiments)

1. **Classify-and-Count** — naive apparent prevalence, fraction of the batch predicted positive at threshold 0.5. No calibration parameters used.
2. **Rogan–Gladen** — `(apparent_prevalence + Sp − 1) / (Se + Sp − 1)`, using the **fixed calibration-pool** Se/Sp (never the batch's own labels), clipped to [0,1]; the raw unbounded value and the denominator J are also recorded per batch.
3. **Mean probability** — mean **raw, uncalibrated** predicted probability over the batch. (A prior experiment, `experiments/prevalence_estimation/prevalence_estimation_report.md` §4, found mean *calibrated* probability performs worse than mean *raw* probability for this model's prevalence estimation; calibration is deliberately not reintroduced here.)
4. **Saerens EM** — Saerens et al. (2002) prior-probability-shift EM adjustment, using the fixed calibration pool's empirical prevalence as π_train, applied iteratively to the batch's own raw probabilities. Assumption (unchanged from the prior cross-fit experiment): P(x|y) is identical between the calibration pool and every evaluation batch; only P(y) is assumed to shift.

### 1.4 Simulated-prevalence grid vs. natural-prevalence condition — kept distinct

Two conditions, **never conflated**:

- **Simulated/imposed prevalence**: batches constructed to hit specific target prevalence levels — **5%, 10%, 20%, 30%, 50%** — at batch sizes **50, 100, 250, 500, 1000**, by class-stratified group-aware sampling as above.
- **Natural prevalence**: batches drawn by unconstrained group-aware random sampling from the evaluation pool (no imposed class ratio), at the same five batch sizes. The realized prevalence in this condition hovers near the evaluation pool's own natural rate (~8%) and varies batch to batch — this is the condition that most resembles a real, un-enriched deployment population, and is reported in its own dedicated tables/plot.

### 1.5 Repetition, aggregation, and reliability classification

Each feasible (batch size, prevalence) configuration was sampled **500 times** with independent seeds. For every repeat, all four methods were applied and compared against that batch's own known true prevalence. Reported per configuration, for signed relative error, **absolute relative error (the primary metric)**, and absolute percentage-point error — **reported separately**, not conflated into one number: the **mean**, the **standard deviation** across the 500 repeats, and the **empirical 2.5th–97.5th percentile range** of the distribution across those repeats.

**Two reliability classifications are reported, pre-specified before any result was inspected, because they diverge sharply at low prevalence:**

| Classification | Rule | Weakness |
|---|---|---|
| `_pp` (percentage-point-based) | ≤2pp mean abs. error → Reliable; ≤5pp → Marginal; else Unreliable | Has a **floor effect**: a few points of bias looks tiny in absolute terms when true prevalence is itself only 5–10%, understating real-world impact. |
| `_relative` (relative-error-based) | ≤5% mean abs. relative error → Reliable; ≤15% → Marginal; else Unreliable | Correctly captures that the same pp error is a much larger *fractional* distortion at low prevalence. **Used as the primary basis for this report's headline conclusion.** |

**A numerical edge case was found and fixed during this experiment:** when a natural-prevalence batch draw contains zero true positives (possible by chance at batch size 50, given the evaluation pool's ~8% base rate — 8 of 500 repeats at batch_size=50 had zero positives), relative error is mathematically undefined (division by zero). Python's `max(0.0, float('nan'))` silently returns `0.0` rather than `nan`, which would have fabricated a spuriously large absolute-relative-error value for those repeats and biased the batch-size-50 natural-condition aggregate. This was caught, fixed (such repeats are now excluded from relative-error aggregates and the excluded count is reported per configuration — e.g., 8/500 for `natural_batch50`), and the experiment rerun before any further analysis.

---

## 2. Feasibility: what the dataset can and cannot support

Of the **25** simulated (batch size × prevalence) combinations requested, **19 were feasible** and **6 were infeasible** given the evaluation pool's 106 available positive images. No infeasible combination was forced by duplicating or manufacturing images; each is reported honestly below.

| Batch size | 5% | 10% | 20% | 30% | 50% |
|---|---|---|---|---|---|
| 50 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 100 | ✅ | ✅ | ✅ | ✅ | ✅ |
| 250 | ✅ | ✅ | ✅ | ✅ | ❌ needs 125 pos, pool has 106 |
| 500 | ✅ | ✅ | ✅ | ❌ needs 150 pos, pool has 106 | ❌ needs 250 pos, pool has 106 |
| 1000 | ✅ | ✅ | ❌ needs 200 pos, pool has 106 | ❌ needs 300 pos, pool has 106 | ❌ needs 500 pos, pool has 106 |

For the natural-prevalence condition, all five batch sizes (50/100/250/500/1000) were feasible, since this condition does not require a disproportionate positive count — it simply draws batch_size images at whatever ratio naturally occurs.

**Interpretation**: the TBX11K-derived evaluation pool used here supports simulating up to 20–30% positive prevalence only at smaller batch sizes, and cannot simulate a 50% (balanced) batch above size 100, nor a 20%+ batch above size 250, without the independent-calibration design this experiment insists on. This is a direct, structural consequence of TB being a low-prevalence condition in the source dataset (only 660 positive images total across the entire 8,260-image TBX11K binary-task pool) — not a limitation of the sampling code.

---

## 3. Results — simulated/imposed-prevalence grid

### 3.1 Mean absolute relative error (%) by method, batch size, and prevalence

(Full per-configuration numbers, CIs, and both reliability classifications are in `prevalence_robustness_results.csv` and `prevalence_robustness_metrics.json`. Four heatmaps — one per method — visualize this full grid: `heatmap_classify-and-count.png`, `heatmap_rogan-gladen.png`, `heatmap_mean_probability.png`, `heatmap_saerens_em.png`.)

| Batch size | Prevalence | Classify-and-Count | Rogan–Gladen | Mean Probability | Saerens EM |
|---|---|---|---|---|---|
| 50 | 5% | 29.7% | 32.3% | 31.4% | 29.6% |
| 50 | 50% | 3.4% | 5.8% | 4.9% | 2.9% |
| 100 | 10% | 10.2% | 14.8% | 9.1% | 11.1% |
| 100 | 50% | 3.1% | **5.1%** (RG's own best cell) | 4.6% | **2.2%** (Saerens EM's own best cell) |
| 250 | 10% | 8.0% | 13.0% | 7.0% | 9.2% |
| 250 | 30% | 1.9% | 6.6% | 2.9% | 2.8% |
| 500 | 20% | **1.8%** | 8.3% | **1.3%** (global best cell, any method) | 4.4% |
| 1000 | 10% | 7.4% | 13.2% | 6.4% | 9.0% |

All figures are mean absolute relative error (%) over 500 repeats, verified directly against `prevalence_robustness_results.csv` (not approximated).

### 3.2 Reliability counts across all 19 feasible simulated configurations (relative-error classification)

| Method | Reliable | Marginal | Unreliable |
|---|---|---|---|
| Classify-and-Count | 8 | 6 | 5 |
| Mean Probability (raw) | 8 | 6 | 5 |
| Saerens EM | 6 | 8 | 5 |
| **Rogan–Gladen** | **0** | **13** | **6** |

### 3.3 Key pattern: prevalence level is the dominant driver; batch size matters far less and plateaus quickly

Across all four methods, **relative error is overwhelmingly determined by the target prevalence level, not the batch size.** Within any fixed prevalence column, error drops only modestly from batch size 50 to ~250 and then **plateaus** — it does not continue improving toward batch size 1000 (e.g., Rogan–Gladen at 10% prevalence: 16.6% at n=50 → 14.8% at n=100 → 13.0% at n=250 → 13.1% at n=500 → 13.2% at n=1000 — essentially flat beyond n≈250). This is expected: larger batches reduce *sampling noise* in the apparent-prevalence estimate, but they do **not** reduce the *systematic bias* coming from Se/Sp estimation error or from the Rogan–Gladen correction's sensitivity to a prevalence regime far from the one the calibration pool itself represents (≈8%). Past a few hundred images, more data narrows the confidence interval around a biased number; it does not remove the bias.

### 3.4 Finding: Rogan–Gladen is the *weakest*, not the strongest, method in this design

This directly **contrasts** with the earlier single-point test evaluation, where Rogan–Gladen (using Se/Sp from the *full* 1,652-image validation set) was the standout best method (0.44% absolute relative error vs. substantially higher for the alternatives). Here, using a calibration pool of only 26 positives (required by the independent-calibration rule for *this* experiment), Rogan–Gladen's relative error is consistently the worst or near-worst across the grid — its mean absolute relative error, averaged across all 19 feasible configurations, is **14.12%**, compared to **9.92%** (Classify-and-Count), **9.97%** (Mean Probability), and **10.09%** (Saerens EM) for the other three methods.

**This is not a contradiction — it is the central methodological finding of this robustness experiment**: Rogan–Gladen's accuracy is highly sensitive to the *size and precision* of the calibration sample used to estimate Se and Sp, especially Se, which here has a 95% Wald CI of [0.821, 1.000] on only 26 calibration positives. The earlier result used a calibration sample 5× larger (132 positives); this one deliberately uses a smaller, strictly held-out slice so that no batch's own data ever leaks into its own correction parameters. **Both results are correct for their respective designs** — together they show that Rogan–Gladen's real-world reliability depends on having a calibration sample with enough positive examples, not just on the method being theoretically unbiased.

---

## 4. Results — natural-prevalence condition (distinct from the simulated grid)

| Batch size | Classify-and-Count | Rogan–Gladen | Mean Probability | Saerens EM |
|---|---|---|---|---|
| 50 | 17.8% | 22.4% | 18.2% | 19.1% |
| 100 | 14.8% | 18.9% | 14.2% | 14.5% |
| 250 | 11.6% | 16.5% | 10.9% | 11.8% |
| 500 | 11.1% | 16.3% | 10.3% | 11.4% |
| 1000 | 10.6% | 15.8% | 9.9% | 11.1% |

(See `natural_prevalence_method_comparison.png`.) All four methods' relative error **decreases monotonically** with batch size here — unlike the simulated grid, because the natural condition's prevalence is fixed near the calibration pool's own ~8% rate, so increasing batch size here genuinely reduces *sampling* noise around a comparatively small, consistent bias, rather than confronting a systematically different prevalence regime. Rogan–Gladen remains the weakest method throughout this condition too, for the same calibration-precision reason as Section 3.4. 0 of 500, 8 of 500 (batch=50 only), and 0 of 500 repeats at the other batch sizes had zero true positives and were excluded from relative-error aggregation as mathematically undefined (Section 1.5).

---

## 5. Limitations (disclosed explicitly, not hidden)

1. **Calibration-sample size is small (26 positives).** This is a direct, necessary consequence of requirement #7 (Se/Sp must never be estimated from the same batch being evaluated) combined with TBX11K's scarce positive class. The wide Se CI (0.821–1.000) means the Rogan–Gladen correction itself carries real statistical uncertainty that this experiment's design surfaces — and that the earlier, larger-calibration-sample experiment did not.
2. **Batches are not independent across repeats or across configurations.** The evaluation pool has only 1,318 images (106 positive); 500 repeats per configuration necessarily reuse images across different draws. This measures estimator variance under repeated finite-pool subsampling, not independent-population replication.
3. **High-prevalence, large-batch combinations are structurally infeasible** with this dataset's positive-class count (Section 2) — this is a property of TBX11K's low-prevalence design, not of the estimation methods.
4. **The "natural prevalence" condition here (~8%) is still a TBX11K-derived sample, not an independently collected real-world population.** No claim is made, and none should be inferred, that these reliability findings generalize to a different clinical population, screening program, or imaging protocol without independent external validation.
5. **The reliability thresholds (2pp/5pp; 5%/15%) are pre-specified conventions for this report**, not externally validated clinical or statistical standards — they are used consistently across all methods and configurations, never adjusted after seeing results.
6. **The reported 2.5th–97.5th percentile ranges characterize estimator variability under repeated finite-pool subsampling from a fixed evaluation pool**, not a formal confidence interval for a true population-level prevalence parameter — the draws are not independent samples from an external population, and the quantity being estimated varies by design across configurations.

---

## 6. Conclusion

**Under which conditions does TUBELENS estimate prevalence reliably, and where does it fail?**

- **Prevalence level is the dominant factor, not batch size.** All four methods are substantially more accurate (relative error) when the batch's true prevalence is at or above ~20%, and substantially worse at 5%, regardless of batch size from 50 to 1,000.
- **Naive Classify-and-Count and mean raw probability are the most consistently reliable methods in this independent-calibration, repeated-sampling design** (8/19 feasible configurations "Reliable," mean absolute relative error ≈9.9% each), **not** Rogan–Gladen (mean absolute relative error 14.12%), which was the strongest method in the earlier single-point test evaluation that used a 5×-larger calibration sample.
- **Rogan–Gladen's reliability is conditional on calibration-sample precision**, not on batch size or prevalence level alone — it is the weakest method here specifically because this experiment's independent-calibration design limits it to 26 calibration positives. With a larger, equally independent calibration sample, its earlier strong performance would likely be recovered — a specific, testable, disclosed hypothesis, not a claim made here.
- **Saerens EM performs best among the four methods specifically at mid-to-high imposed prevalence** (e.g., 50% prevalence, batch 100: 2.2% relative error, its own best cell) but is comparatively weaker at low (5-10%) prevalence, where it is worse than the naive counting methods. **The single best result in the entire grid belongs to mean raw probability** (batch size 500, 20% prevalence: 1.3% relative error), closely followed by Classify-and-Count at the same configuration (1.8%).
- **No method in this experiment reliably estimates prevalence at 5% target prevalence**, regardless of batch size (all four methods: 16-32% relative error) — this is the clearest, most consistent failure region identified.
- **This experiment does not alter, and is not used to select, the model's production prevalence-estimation configuration.** The already-reported official Rogan–Gladen-at-0.5 test result (+0.44% signed error, using the full validation set for calibration) stands as a completed, separate evaluation.

**No claim of generalization to real-world TB populations is made.** TBX11K is a curated research dataset with ~8% positive prevalence by its own design; this experiment's simulated higher-prevalence batches are constructed by resampling within that same dataset's existing images, not by collecting data from a differently-prevalent population. Any deployment-prevalence claim would require independent external validation on a genuinely different, prospectively-collected population — which this project has not performed.

---

## 7. Output files

All under `experiments/prevalence_estimation/robustness_experiment/`:

| File | Contents |
|---|---|
| `prevalence_robustness_report.md` / `.pdf` | This report |
| `prevalence_robustness_metrics.json` | Full methodology, calibration pool stats, feasibility log, and per-configuration results (mean/std/95% CI for all four error types + both reliability classifications) for every simulated and natural condition |
| `prevalence_robustness_results.csv` | Flat, 96-row table (one row per method × configuration) for direct analysis |
| `heatmap_classify-and-count.png`, `heatmap_rogan-gladen.png`, `heatmap_mean_probability.png`, `heatmap_saerens_em.png` | 300-DPI heatmaps: mean absolute relative error (%) across the full batch-size × prevalence grid, per method, infeasible cells marked N/A |
| `rogan_gladen_error_vs_batch_size.png` | 300-DPI line plot: Rogan–Gladen's mean absolute pp error vs. batch size, one line per prevalence level |
| `natural_prevalence_method_comparison.png` | 300-DPI line plot: all four methods' mean absolute relative error vs. batch size, natural-prevalence condition only |

Checkpoint and all prior official evaluation/prevalence results were read only by path reference (never opened) and are otherwise completely untouched by this experiment.
