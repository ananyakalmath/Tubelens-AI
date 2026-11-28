#!/usr/bin/env python3
"""
Aggregate all 5 completed cross-validation folds' SWA metrics
(experiments/hybrid_cnn_vit_v2_training/cross_validation/fold{N}_swa_metrics.json)
into a single report: per-fold table, mean +/- std per metric, and an
EXPLICIT, clearly-labeled comparison against (never a merge with) the
original held-out TEST set result.

Pure aggregation of already-saved files -- loads no checkpoint, runs no
inference, modifies nothing upstream.

Usage:
    python scripts/summarize_cv_results.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CV_OUT_DIR = PROJECT_ROOT / "experiments" / "hybrid_cnn_vit_v2_training" / "cross_validation"
BASELINE_TEST_METRICS = PROJECT_ROOT / "experiments/hybrid_cnn_vit_v2_training/final_evaluation_swa_model/test_metrics.json"

METRICS = ["pr_auc", "roc_auc", "accuracy", "precision", "recall", "specificity", "f1"]


def main() -> int:
    fold_results = []
    missing = []
    for fold in range(5):
        p = CV_OUT_DIR / f"fold{fold}_swa_metrics.json"
        if not p.is_file():
            missing.append(fold)
            continue
        fold_results.append(json.loads(p.read_text()))

    if missing:
        print(f"WARNING: fold(s) {missing} have not been run yet (no fold{{N}}_swa_metrics.json found). "
              f"Summarizing only the {len(fold_results)} fold(s) available.", file=sys.stderr)

    if not fold_results:
        print("No fold results found. Run scripts/train_cv_fold.py and scripts/run_swa_cv_fold.py for at "
              "least one fold first.", file=sys.stderr)
        return 1

    per_fold_table = []
    for r in fold_results:
        row = {"fold": r["fold"]}
        row.update({m: r[m] for m in METRICS})
        row["confusion_matrix"] = r["confusion_matrix"]
        per_fold_table.append(row)
    per_fold_table.sort(key=lambda x: x["fold"])

    summary = {"n_folds_completed": len(fold_results), "missing_folds": missing, "per_fold": per_fold_table}
    for m in METRICS:
        vals = np.array([r[m] for r in fold_results])
        summary[f"{m}_mean"] = float(vals.mean())
        summary[f"{m}_std"] = float(vals.std())
        summary[f"{m}_min"] = float(vals.min())
        summary[f"{m}_max"] = float(vals.max())

    baseline = None
    if BASELINE_TEST_METRICS.is_file():
        baseline = json.loads(BASELINE_TEST_METRICS.read_text())

    (CV_OUT_DIR / "cv_summary.json").write_text(json.dumps({
        "note": "5-fold cross-validation results, evaluated on EACH FOLD'S OWN held-out validation fold "
                "(carved from the original 5,664-image TRAIN partition only). This is DISTINCT FROM, and "
                "NOT a replacement for, the original one-time official TEST set evaluation referenced below "
                "under 'baseline_test_reference' -- that result was obtained on a completely separate "
                "944-image held-out partition and is reproduced here for reference only, unmodified.",
        "cross_validation_summary": summary,
        "baseline_test_reference": baseline if baseline else "not found at expected path",
    }, indent=2))

    print("\n" + "=" * 100)
    print("5-FOLD CROSS-VALIDATION RESULTS (each fold evaluated on its OWN validation fold)")
    print("=" * 100)
    header = f"{'Fold':<6}" + "".join(f"{m:>12}" for m in METRICS)
    print(header)
    for row in per_fold_table:
        print(f"{row['fold']:<6}" + "".join(f"{row[m]:>12.4f}" for m in METRICS))
    print("-" * 100)
    mean_row = "Mean  " + "".join(f"{summary[f'{m}_mean']:>12.4f}" for m in METRICS)
    std_row = "Std   " + "".join(f"{summary[f'{m}_std']:>12.4f}" for m in METRICS)
    print(mean_row)
    print(std_row)
    print("=" * 100)
    print("\nNOTE: the above are 5-fold CV results on validation-fold data carved from the ORIGINAL TRAIN "
          "partition. They are DISTINCT from, and must never be presented as, the original one-time official "
          "TEST set result:")
    if baseline:
        print(f"  Original TEST set (944 images, evaluated once, UNCHANGED by this CV run): "
              f"PR-AUC={baseline.get('pr_auc', baseline.get('metrics', {}).get('pr_auc', 'n/a'))}")
    print(f"\nFull report: {CV_OUT_DIR / 'cv_summary.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
