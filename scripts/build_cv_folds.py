#!/usr/bin/env python3
"""
Build 5-fold StratifiedGroupKFold cross-validation manifests from the
EXISTING 5,664-image train.csv partition ONLY.

Never reads val.csv (1,652 images) or test.csv (944 images) -- those
remain completely untouched by cross-validation, per explicit instruction.
Uses the SAME StratifiedGroupKFold mechanism (same key columns:
binary_label for stratification, duplicate_group_id for grouping) already
established in src/dataset/split_builder.py, just extended to retain all
5 folds instead of only fold 0.

Writes, per fold i in 0..4:
  data/splits/tbx11k_binary_v1_cv5/fold{i}_train.csv
  data/splits/tbx11k_binary_v1_cv5/fold{i}_val.csv

Plus a leakage-verification report covering:
  - every one of the 5,664 training images appears in exactly one
    validation fold across the 5 folds (no image missing, none duplicated)
  - no duplicate_group_id crosses the train/val boundary WITHIN any fold
  - the fold assignment is reproducible under the fixed seed
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402

logger = get_logger("build_cv_folds")

SOURCE_TRAIN_CSV_NAME = "train.csv"  # the 5,664-image partition only -- val.csv/test.csv never referenced
OUT_DIR = PROJECT_ROOT / "data" / "splits" / "tbx11k_binary_v1_cv5"
N_SPLITS = 5


def build_folds(train_df: pd.DataFrame, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    y = (train_df["binary_label"] == "positive").astype(int).to_numpy()
    groups = train_df["duplicate_group_id"].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
    return list(sgkf.split(np.zeros(len(train_df)), y, groups))


def verify_leakage_safety(train_df: pd.DataFrame, fold_assignments: list[tuple[np.ndarray, np.ndarray]]) -> dict:
    checks = {}

    # 1. Every image appears in exactly one validation fold across all 5 folds.
    val_idx_per_fold = [val_idx for _, val_idx in fold_assignments]
    all_val_idx = np.concatenate(val_idx_per_fold)
    n_total = len(train_df)
    checks["every_image_in_exactly_one_val_fold"] = {
        "passed": bool(len(all_val_idx) == n_total and len(set(all_val_idx.tolist())) == n_total),
        "total_images": n_total, "total_val_assignments": int(len(all_val_idx)),
        "unique_val_assignments": int(len(set(all_val_idx.tolist()))),
    }

    # 2. No duplicate_group_id crosses the train/val boundary WITHIN any fold.
    per_fold_group_crossing = []
    for i, (train_idx, val_idx) in enumerate(fold_assignments):
        train_groups = set(train_df.iloc[train_idx]["duplicate_group_id"])
        val_groups = set(train_df.iloc[val_idx]["duplicate_group_id"])
        crossing = train_groups & val_groups
        per_fold_group_crossing.append({"fold": i, "crossing_group_count": len(crossing),
                                         "crossing_groups_sample": sorted(crossing)[:5]})
    checks["no_duplicate_group_crosses_fold_boundary"] = {
        "passed": all(f["crossing_group_count"] == 0 for f in per_fold_group_crossing),
        "per_fold": per_fold_group_crossing,
    }

    # 3. No fold's validation set overlaps another fold's validation set (mutual exclusivity).
    overlaps = []
    for i in range(N_SPLITS):
        for j in range(i + 1, N_SPLITS):
            overlap = set(val_idx_per_fold[i].tolist()) & set(val_idx_per_fold[j].tolist())
            if overlap:
                overlaps.append({"fold_a": i, "fold_b": j, "overlap_count": len(overlap)})
    checks["val_folds_mutually_exclusive"] = {"passed": len(overlaps) == 0, "overlaps_found": overlaps}

    return checks


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg = load_config("configs/hybrid_cnn_vit_v2.yaml")
    hcfg = cfg["hybrid_cnn_vit_v2_training"]
    seed = hcfg.get("seed", cfg["project"]["seed"])

    split_dir = resolve_path(hcfg["split_dir"])
    train_csv_path = split_dir / SOURCE_TRAIN_CSV_NAME
    logger.info("Loading SOURCE train.csv ONLY (val.csv and test.csv are never read by this script): %s",
                train_csv_path)
    train_df = pd.read_csv(train_csv_path, dtype={"duplicate_group_id": str})
    logger.info("Loaded %d images (positive=%d, negative=%d) from the original training partition.",
                len(train_df), (train_df["binary_label"] == "positive").sum(),
                (train_df["binary_label"] == "negative").sum())

    fold_assignments = build_folds(train_df, seed)
    leakage_checks = verify_leakage_safety(train_df, fold_assignments)

    all_passed = all(v["passed"] for v in leakage_checks.values())
    logger.info("Leakage safety checks: %s", "ALL PASSED" if all_passed else "FAILURE DETECTED")
    for name, result in leakage_checks.items():
        logger.info("  %s: %s", name, "PASS" if result["passed"] else "FAIL")
    if not all_passed:
        logger.error("REFUSING to write fold manifests: leakage safety check failed. See report for detail.")
        (OUT_DIR / "leakage_verification_FAILED.json").write_text(json.dumps(leakage_checks, indent=2, default=str))
        return 1

    # Reproducibility re-check: rebuild folds a second time with the same seed, confirm identical assignment.
    fold_assignments_rerun = build_folds(train_df, seed)
    reproducible = all(
        np.array_equal(np.sort(a[0]), np.sort(b[0])) and np.array_equal(np.sort(a[1]), np.sort(b[1]))
        for a, b in zip(fold_assignments, fold_assignments_rerun)
    )
    logger.info("Reproducibility re-check (same seed, rebuilt from scratch): %s",
                "IDENTICAL" if reproducible else "DIFFERENT -- NOT REPRODUCIBLE")

    fold_summary = []
    for i, (train_idx, val_idx) in enumerate(fold_assignments):
        fold_train_df = train_df.iloc[train_idx].reset_index(drop=True)
        fold_val_df = train_df.iloc[val_idx].reset_index(drop=True)
        fold_train_df.to_csv(OUT_DIR / f"fold{i}_train.csv", index=False)
        fold_val_df.to_csv(OUT_DIR / f"fold{i}_val.csv", index=False)
        summary = {
            "fold": i,
            "train_n": len(fold_train_df),
            "train_positive": int((fold_train_df["binary_label"] == "positive").sum()),
            "train_negative": int((fold_train_df["binary_label"] == "negative").sum()),
            "val_n": len(fold_val_df),
            "val_positive": int((fold_val_df["binary_label"] == "positive").sum()),
            "val_negative": int((fold_val_df["binary_label"] == "negative").sum()),
        }
        fold_summary.append(summary)
        logger.info("Fold %d: train=%d (pos=%d,neg=%d) val=%d (pos=%d,neg=%d)",
                    i, summary["train_n"], summary["train_positive"], summary["train_negative"],
                    summary["val_n"], summary["val_positive"], summary["val_negative"])

    report = {
        "source_train_csv": str(train_csv_path.relative_to(PROJECT_ROOT)),
        "source_train_n": len(train_df),
        "note": "val.csv and test.csv from the original split were never read by this script. "
                "This builds 5-fold CV manifests strictly from the 5,664-image train partition.",
        "n_splits": N_SPLITS, "seed": seed, "shuffle": True,
        "reproducible_on_rerun": bool(reproducible),
        "leakage_checks": leakage_checks,
        "fold_summary": fold_summary,
    }
    (OUT_DIR / "cv_fold_build_report.json").write_text(
        json.dumps(report, indent=2, default=lambda o: int(o) if isinstance(o, np.integer) else str(o)))
    logger.info("Wrote fold manifests and verification report to %s", OUT_DIR)
    return 0


if __name__ == "__main__":
    sys.exit(main())
