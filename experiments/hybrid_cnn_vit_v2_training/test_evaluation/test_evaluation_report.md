# TUBELENS AI — Hybrid CNN–ViT V2 (Epoch 46): First Independent Test-Set Evaluation

**Status: COMPLETE.** This is the first and only time the held-out test split (`data/splits/tbx11k_binary_v1_with_test/test.csv`, 944 images) has been used for anything in this project. No training, fine-tuning, checkpoint modification, or threshold selection was performed using test labels at any point.

---

## 0. Scope and Rules Followed

- Checkpoint, train/val manifests, and all other prior artifacts: **read-only**, never modified.
- No additional experiments launched.
- No samples excluded after inspecting results.
- The classification threshold used to score the test set was **frozen using validation predictions only**, written to disk (`_threshold_freeze_pre_test.json`) **before** the test manifest or test images were loaded.
- Test labels were used **only** to (a) score the two already-frozen thresholds, and (b) compute the threshold-independent ROC-AUC / PR-AUC and their bootstrap confidence intervals.

---

## 1. Pre-Execution Integrity Checks

| # | Check | Result |
|---|---|---|
| 1 | Checkpoint is from `outputs/checkpoints/classifier_v2/hybrid_v2/hybrid_v2_best.pt` (the real full run), **not** `classifier_v2_sanity_check/` | **PASSED** |
| 2 | `test.csv` manifest shape: 944 total images | **PASSED** — 944 total, **76 positive / 868 negative**, exact match to spec |
| 3 | No overlap between train / val / test on `filename`, `md5_hash`, and `duplicate_group_id` | **PASSED** — all three pairwise overlaps are 0 across all three columns |
| 4 | Validation-selected decision threshold frozen before any test access | **PASSED** — no prior saved threshold existed, so one was derived from val predictions only (see §3) and persisted to disk first |
| 5 | Inference preprocessing matches the original training pipeline | **PASSED** — same `ActiveTBClassifierDataset` class, same `hybrid_cnn_vit_v2_training` config section (`input_size=224`, `normalize_mean/std=(0.5,0.5,0.5)`, `augment=False`), identical to how `train_classifier_v2.py` builds its validation loader |

**Checkpoint identity**
- Path: `outputs/checkpoints/classifier_v2/hybrid_v2/hybrid_v2_best.pt`
- MD5: `84820692018fa5e6d32bf3ad6f544d51`
- Saved at epoch 45 (0-indexed) = **Epoch 46** (human-numbered), `best_val_pr_auc` recorded at save time = **0.97521742890841**

**Minor note (not a leakage issue):** 15 `md5_hash` values occur exactly twice *within* `test.csv` itself (all negative-class, near-duplicate images). Verified these have **zero** overlap with train or val — purely an internal duplicate within the held-out set, left untouched per the "do not exclude samples" rule.

---

## 2. Validation Results (historical — reproduced here only to freeze the threshold)

These numbers are **not new**; they reproduce the V2 training report's validation metrics exactly, confirming the checkpoint and val set are unchanged since training:

| Threshold | Accuracy | Precision | Recall | Specificity | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| 0.5 (default) | 0.9891 | 0.9254 | 0.9394 | 0.9934 | 0.9323 | 0.9967 | 0.9752 |
| **0.7546** (frozen, val-selected for R≥0.90) | 0.9897 | 0.9675 | 0.9015 | 0.9974 | 0.9333 | 0.9967 | 0.9752 |

Val PR-AUC recomputed just now (0.97521742890841) matches both the checkpoint's saved value and the original V2 training report **to the full decimal** — confirming the checkpoint and validation manifest are byte-identical to the training run.

**Frozen decision threshold for test scoring: `0.7546482682228088`** (recall-target = 0.90, derived from validation predictions only, before any test data was loaded).

---

## 3. TEST RESULTS — Hybrid CNN–ViT V2, Epoch 46 (944 images: 76 positive / 868 negative)

**This is the new result.** Everything below is the model's performance on data it has never influenced in any way — not during training, not during architecture selection, not during threshold selection.

| Metric | @ threshold = 0.5 (default) | @ threshold = 0.7546 (frozen, val-selected) |
|---|---|---|
| Accuracy | 0.9862 | 0.9894 |
| Precision | 0.8889 | 0.9342 |
| Recall (Sensitivity) | 0.9474 | 0.9342 |
| Specificity | 0.9896 | 0.9942 |
| F1 | 0.9172 | 0.9342 |
| Balanced Accuracy | 0.9685 | 0.9642 |
| Confusion Matrix (TN/FP/FN/TP) | 859 / 9 / 4 / **72** | 863 / 5 / 5 / **71** |

**Threshold-independent metrics (test):**

| Metric | Value | Stratified bootstrap 95% CI (n=5000, seed=42) |
|---|---|---|
| ROC-AUC | **0.9954** | [0.9899, 0.9995] |
| PR-AUC (Average Precision) | **0.9734** | [0.9455, 0.9954] |

At the default 0.5 threshold, the model misses **4 of 76** test-positive images (FN=4) and raises **9** false alarms out of 868 negatives. At the frozen validation-selected threshold (0.7546), it trades a little recall for much higher precision: **5** false negatives, **5** false positives.

### Validation vs. Test, side by side

| | Val PR-AUC | Val ROC-AUC | Test PR-AUC | Test ROC-AUC |
|---|---|---|---|---|
| Hybrid V2 (Epoch 46) | 0.9752 | 0.9967 | **0.9734** | **0.9954** |

The test-set PR-AUC (0.9734) is **within the bootstrap CI band and only 0.0018 below** the validation PR-AUC (0.9752) — essentially no generalization gap, on a held-out set that was never seen during model selection or training in any form.

---

## 4. Cross-Validation of This Evaluation

Two independent code paths were run and agree exactly:

1. `scripts/evaluate_classifier_v2.py --checkpoint best --split test --allow-test` (the exact command specified) — default-threshold-0.5 row: accuracy=0.9862, precision=0.8889, recall=0.9474, specificity=0.9896, f1=0.9172, roc_auc=0.9954, pr_auc=0.9734, confusion matrix TN=859/FP=9/FN=4/TP=72.
2. `scripts/run_test_evaluation_v2.py` (this evaluation's dedicated script, producing all required artifacts) — **identical** numbers at threshold 0.5.

**Important caveat about the specified command's own output:** `evaluate_classifier_v2.py` also prints a second row, `recall_prioritized_threshold_target_0.9`, computed using a threshold **derived from whichever split it's run on** — when run with `--split test`, that threshold (0.958 in this run) is derived from **test labels**, which would violate the "do not tune thresholds using test labels" rule if treated as an official result. It was run only for traceability of the exact requested command; **that specific row is explicitly excluded from this report's official findings.** The only threshold-based test metrics reported above come from the threshold frozen on validation data alone, in §2.

---

## 5. Output Files

All under `experiments/hybrid_cnn_vit_v2_training/test_evaluation/`:

| File | Contents |
|---|---|
| `test_evaluation_report.md` / `.pdf` | This report |
| `test_metrics.json` | All test metrics at both thresholds, bootstrap CIs, confusion matrices |
| `test_predictions.csv` | Per-image: path, true label, predicted probability, predicted label at each threshold |
| `evaluation_metadata.json` | Checkpoint identity/checksum, all 5 integrity-check results, dataset counts, environment, timings |
| `confusion_matrix.png` | Test confusion matrices at both thresholds |
| `precision_recall_curve.png` | Test PR curve with both operating points marked |
| `roc_curve.png` | Test ROC curve with both operating points marked |
| `_threshold_freeze_pre_test.json` | The threshold-freeze record, timestamped and written before test.csv was ever read |

---

## 6. Summary

- **Test PR-AUC: 0.9734** (95% CI [0.9455, 0.9954]) — vs. validation 0.9752.
- **Test ROC-AUC: 0.9954** (95% CI [0.9899, 0.9995]) — vs. validation 0.9967.
- No meaningful validation→test generalization gap.
- Checkpoint, split manifests, and preprocessing all verified identical to the training run; zero train/val/test leakage; threshold frozen on validation data only, before test access.
- This was a one-time, read-only evaluation. No further test-set access has occurred.
