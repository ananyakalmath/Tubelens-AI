"""
Leakage-safe, group-aware, class-stratified train/validation split
construction for the TBX11K binary (Active-TB vs Non-TB) classification
task — Prompt 4.

This module is PURE COMPUTATION: it never reads or writes anything outside
what is handed to it (image records, labels), and never touches
`data/raw/TBX11K/`. The orchestrator script (`scripts/build_tbx11k_splits.py`)
is responsible for all I/O (reading the dataset read-only, writing the
generated manifests under `data/splits/`).

Algorithm (documented per Prompt 4 requirement):
  1. Build the eligible candidate pool: images from health/, sick/, tb/
     whose verified label maps to 'positive' or 'negative' (see
     `src.dataset.labels.classify_binary_task`). test/ and extra/* are never
     part of this pool; latent-only and no-box-annotation tb/ images are
     excluded even though they are verified, because they are neither
     positive nor negative for this task.
  2. Assign every eligible image to a duplicate GROUP based on its MD5
     hash. A group with only one member is a singleton group. Group IDs are
     assigned deterministically by sorting the set of unique MD5 hashes
     lexicographically and numbering them — this does not depend on
     filesystem iteration order, so it is stable across runs and machines.
  3. Verify every group is label-pure (all members map to the same
     positive/negative class). If any group is NOT pure, this is a data
     integrity problem more serious than a simple split decision — the
     caller must stop and report it (`ConflictingGroupLabelError`), not
     silently resolve it by, e.g., majority vote.
  4. Split GROUPS (never individual images) into train/validation using
     scikit-learn's `StratifiedGroupKFold`, which partitions examples into
     K folds such that (a) no group is split across folds and (b) the
     per-fold class distribution is kept as close as possible to the
     overall distribution. For a target train:val ratio of 80:20, we use
     K = round(1 / (1 - train_frac)) = 5 folds and take one fold as the
     validation set, the remaining four as training. This is a standard,
     reproducible way to get a group-respecting stratified split at an
     arbitrary ratio from a K-fold splitter, and is deterministic for a
     fixed `random_state`.
  5. If the achieved split deviates from the requested ratio or class
     balance beyond a documented tolerance, this is reported rather than
     silently accepted — see `evaluate_fold_quality`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from src.dataset.inventory import ImageRecord
from src.dataset.labels import VERIFIED_LABELLED_FOLDERS, classify_binary_task
from src.utils.logging_utils import get_logger

logger = get_logger("src.dataset.split_builder", log_to_file=False)

ELIGIBLE_DATAFRAME_COLUMNS = [
    "image_path", "filename", "binary_label", "class_name",
    "md5_hash", "duplicate_group_id", "source_folder",
]


class ConflictingGroupLabelError(Exception):
    """Raised when a single MD5 duplicate group contains both positive and
    negative images — a data integrity problem that must be surfaced, not
    silently resolved (per Prompt 4, Task 3, requirement 8)."""


# ------------------------------------------------------------------------------
# Step 1 — eligible pool
# ------------------------------------------------------------------------------
def build_eligible_dataframe(
    records: list[ImageRecord], labels: dict[str, str]
) -> pd.DataFrame:
    """Filter image records down to the verified, eligible binary-task pool.

    Eligible = folder in {health, sick, tb} AND verified label classifies
    to 'positive' or 'negative' (see `classify_binary_task`). Everything
    else (test/, extra/*, latent-only tb, no-box-annotation tb) is dropped
    here and never reaches the split logic.
    """
    rows = []
    for r in records:
        if r.folder_category not in VERIFIED_LABELLED_FOLDERS:
            continue
        class_name = labels[r.imgs_relative_path]
        binary_label = classify_binary_task(class_name)
        if binary_label not in ("positive", "negative"):
            continue
        if not r.md5:
            logger.warning("Eligible image has no md5 (unreadable?), excluding: %s", r.imgs_relative_path)
            continue
        rows.append({
            "image_path": r.relative_path,        # relative to dataset_root, e.g. "imgs/health/h0001.png"
            "filename": r.filename,
            "binary_label": binary_label,
            "class_name": class_name,
            "md5_hash": r.md5,
            "source_folder": r.folder_category,
        })
    df = pd.DataFrame(rows, columns=ELIGIBLE_DATAFRAME_COLUMNS[:-2] + ["source_folder"])
    logger.info(
        "Built eligible pool: %d images (positive=%d, negative=%d)",
        len(df), (df["binary_label"] == "positive").sum(), (df["binary_label"] == "negative").sum(),
    )
    return df


# ------------------------------------------------------------------------------
# Step 2 — stable duplicate group IDs
# ------------------------------------------------------------------------------
def assign_duplicate_group_ids(df: pd.DataFrame) -> pd.DataFrame:
    """Add a `duplicate_group_id` column, deterministic across runs.

    Group IDs are assigned by sorting the DISTINCT md5 hashes present in
    `df` lexicographically and numbering them `grp_000000`, `grp_000001`,
    ... — independent of row order, so re-running this on the same
    eligible pool always yields the same group IDs.
    """
    out = df.copy()
    unique_md5_sorted = sorted(out["md5_hash"].unique())
    md5_to_gid = {md5: f"grp_{i:06d}" for i, md5 in enumerate(unique_md5_sorted)}
    out["duplicate_group_id"] = out["md5_hash"].map(md5_to_gid)
    logger.info("Assigned %d duplicate group IDs for %d images.", len(unique_md5_sorted), len(out))
    return out


# ------------------------------------------------------------------------------
# Step 3 — label-purity verification
# ------------------------------------------------------------------------------
def verify_group_label_consistency(df: pd.DataFrame) -> None:
    """Raise ConflictingGroupLabelError if any duplicate group mixes
    positive and negative images. Never resolves the conflict itself."""
    conflicts = []
    for gid, group in df.groupby("duplicate_group_id"):
        unique_labels = group["binary_label"].unique()
        if len(unique_labels) > 1:
            conflicts.append({
                "duplicate_group_id": gid,
                "md5_hash": group["md5_hash"].iloc[0],
                "labels_found": sorted(unique_labels),
                "image_paths": group["image_path"].tolist(),
            })
    if conflicts:
        logger.error("Found %d duplicate group(s) with CONFLICTING positive/negative labels.", len(conflicts))
        raise ConflictingGroupLabelError(conflicts)
    logger.info("Verified: all %d duplicate groups are label-pure (no positive/negative conflicts).",
                df["duplicate_group_id"].nunique())


# ------------------------------------------------------------------------------
# Step 4 — group-aware stratified split
# ------------------------------------------------------------------------------
@dataclass
class SplitFoldQuality:
    n_splits: int
    val_fold_index: int
    train_count: int
    val_count: int
    train_positive: int
    train_negative: int
    val_positive: int
    val_negative: int
    achieved_val_fraction: float
    achieved_train_positive_fraction: float  # train_positive / (train_positive+val_positive)


def split_groups_stratified(
    df: pd.DataFrame, train_frac: float = 0.8, seed: int = 42
) -> tuple[pd.DataFrame, pd.DataFrame, SplitFoldQuality]:
    """Group-aware, class-stratified split of `df` into (train_df, val_df).

    Uses StratifiedGroupKFold with K = round(1 / (1 - train_frac)) folds
    (K=5 for an 80/20 target) and takes fold index 0 as validation, folds
    1..K-1 combined as training. `random_state=seed` makes the fold
    assignment reproducible. By construction, StratifiedGroupKFold never
    splits a `duplicate_group_id` across folds, and groups do not need to
    be held in memory by this function beyond what's in `df`.
    """
    n_splits = round(1.0 / (1.0 - train_frac))
    if n_splits < 2:
        raise ValueError(f"train_frac={train_frac} does not yield a usable fold count.")

    y = (df["binary_label"] == "positive").astype(int).to_numpy()
    groups = df["duplicate_group_id"].to_numpy()

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = list(sgkf.split(np.zeros(len(df)), y, groups))

    val_fold_index = 0
    val_idx = folds[val_fold_index][1]
    train_idx = np.setdiff1d(np.arange(len(df)), val_idx, assume_unique=False)

    train_df = df.iloc[train_idx].reset_index(drop=True)
    val_df = df.iloc[val_idx].reset_index(drop=True)

    quality = SplitFoldQuality(
        n_splits=n_splits,
        val_fold_index=val_fold_index,
        train_count=len(train_df),
        val_count=len(val_df),
        train_positive=int((train_df["binary_label"] == "positive").sum()),
        train_negative=int((train_df["binary_label"] == "negative").sum()),
        val_positive=int((val_df["binary_label"] == "positive").sum()),
        val_negative=int((val_df["binary_label"] == "negative").sum()),
        achieved_val_fraction=len(val_df) / len(df),
        achieved_train_positive_fraction=(
            (train_df["binary_label"] == "positive").sum()
            / max(1, y.sum())
        ),
    )
    logger.info(
        "Split complete: train=%d (pos=%d, neg=%d), val=%d (pos=%d, neg=%d), val_fraction=%.4f",
        quality.train_count, quality.train_positive, quality.train_negative,
        quality.val_count, quality.val_positive, quality.val_negative,
        quality.achieved_val_fraction,
    )
    return train_df, val_df, quality


def evaluate_fold_quality(quality: SplitFoldQuality, target_train_frac: float = 0.8,
                           tolerance: float = 0.02) -> list[str]:
    """Return a list of human-readable WARNING strings if the achieved split
    deviates from the requested train/val ratio or class balance beyond
    `tolerance` (as an absolute fraction, e.g. 0.02 = 2 percentage points).
    Empty list means the split is within tolerance.
    """
    warnings: list[str] = []
    achieved_train_frac = 1 - quality.achieved_val_fraction
    if abs(achieved_train_frac - target_train_frac) > tolerance:
        warnings.append(
            f"Achieved train fraction {achieved_train_frac:.4f} deviates from target "
            f"{target_train_frac:.4f} by more than {tolerance:.2%}."
        )
    total_pos = quality.train_positive + quality.val_positive
    if total_pos > 0:
        pos_val_frac = quality.val_positive / total_pos
        if abs(pos_val_frac - (1 - target_train_frac)) > tolerance:
            warnings.append(
                f"Positive-class validation fraction {pos_val_frac:.4f} deviates from target "
                f"{1 - target_train_frac:.4f} by more than {tolerance:.2%}."
            )
    return warnings


# ------------------------------------------------------------------------------
# Task 6 — independent, automated post-hoc validation of the written split
# ------------------------------------------------------------------------------
@dataclass
class ValidationResult:
    check: str
    passed: bool
    detail: str
    critical: bool = True


def validate_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    eligible_df: pd.DataFrame,
    all_records: list[ImageRecord],
    dataset_root: Path,
    seed: int,
    train_frac: float = 0.8,
) -> list[ValidationResult]:
    """Independently re-verify the split from scratch — does not assume the
    functions above behaved correctly, re-derives everything needed from
    `train_df`/`val_df`/`eligible_df`/`all_records` directly.

    Returns one `ValidationResult` per check (see Prompt 4, Task 6, items
    1-9). The caller should treat any `critical=True, passed=False` result
    as a reason to NOT declare the split successful.
    """
    results: list[ValidationResult] = []
    combined = pd.concat([train_df, val_df], ignore_index=True)

    # 1. Every eligible image appears exactly once (in train XOR val).
    eligible_paths = set(eligible_df["image_path"])
    combined_paths = combined["image_path"].tolist()
    combined_path_counts = pd.Series(combined_paths).value_counts()
    missing = eligible_paths - set(combined_paths)
    duplicated_assignments = combined_path_counts[combined_path_counts > 1]
    passed_1a = len(missing) == 0
    passed_1b = len(duplicated_assignments) == 0
    results.append(ValidationResult(
        "every_eligible_image_assigned_exactly_once",
        passed_1a and passed_1b,
        f"missing={len(missing)} ({sorted(missing)[:5]}), "
        f"assigned_more_than_once={len(duplicated_assignments)} "
        f"({duplicated_assignments.to_dict() if len(duplicated_assignments) else '{}'})",
    ))

    # 2. No excluded image appears in either manifest.
    excluded_paths = {
        r.relative_path for r in all_records
        if r.relative_path not in eligible_paths
    }
    leaked_excluded = set(combined_paths) & excluded_paths
    results.append(ValidationResult(
        "no_excluded_image_in_manifests",
        len(leaked_excluded) == 0,
        f"leaked_excluded_count={len(leaked_excluded)} {sorted(leaked_excluded)[:5]}",
    ))

    # 3. No blind-test image appears in either manifest.
    test_paths = {r.relative_path for r in all_records if r.folder_category == "test"}
    leaked_test = set(combined_paths) & test_paths
    results.append(ValidationResult(
        "no_blind_test_image_in_manifests",
        len(leaked_test) == 0,
        f"leaked_test_count={len(leaked_test)} {sorted(leaked_test)[:5]}",
    ))

    # 4. No external extra/* image appears in either manifest.
    extra_paths = {
        r.relative_path for r in all_records
        if r.folder_category in ("extra_da_db", "extra_mc_shenzhen")
    }
    leaked_extra = set(combined_paths) & extra_paths
    results.append(ValidationResult(
        "no_extra_image_in_manifests",
        len(leaked_extra) == 0,
        f"leaked_extra_count={len(leaked_extra)} {sorted(leaked_extra)[:5]}",
    ))

    # 5. No MD5 duplicate group crosses train and validation.
    train_groups = set(train_df["duplicate_group_id"])
    val_groups = set(val_df["duplicate_group_id"])
    crossing_groups = train_groups & val_groups
    results.append(ValidationResult(
        "no_duplicate_group_crosses_split",
        len(crossing_groups) == 0,
        f"crossing_group_count={len(crossing_groups)} {sorted(crossing_groups)[:5]}",
    ))

    # 6. No conflicting positive/negative labels within any group (re-check on combined).
    conflict_groups = [
        gid for gid, g in combined.groupby("duplicate_group_id")
        if g["binary_label"].nunique() > 1
    ]
    results.append(ValidationResult(
        "no_conflicting_labels_within_group",
        len(conflict_groups) == 0,
        f"conflicting_group_count={len(conflict_groups)} {conflict_groups[:5]}",
    ))

    # 7. All referenced image paths exist on disk.
    missing_on_disk = [p for p in combined_paths if not (dataset_root / p).is_file()]
    results.append(ValidationResult(
        "all_referenced_paths_exist_on_disk",
        len(missing_on_disk) == 0,
        f"missing_on_disk_count={len(missing_on_disk)} {missing_on_disk[:5]}",
    ))

    # 8. All labels belong to the expected binary classes.
    bad_labels = set(combined["binary_label"].unique()) - {"positive", "negative"}
    results.append(ValidationResult(
        "all_labels_are_expected_binary_classes",
        len(bad_labels) == 0,
        f"unexpected_labels={sorted(bad_labels)}",
    ))

    # 9. The split is reproducible with the given seed — rebuild from the
    # SAME eligible_df + group ids and confirm identical image assignment.
    redo_train, redo_val, _ = split_groups_stratified(eligible_df, train_frac=train_frac, seed=seed)
    reproducible = (
        set(redo_train["image_path"]) == set(train_df["image_path"])
        and set(redo_val["image_path"]) == set(val_df["image_path"])
    )
    results.append(ValidationResult(
        "reproducible_with_fixed_seed",
        reproducible,
        f"seed={seed}: {'identical assignment on re-run' if reproducible else 'DIFFERENT assignment on re-run'}",
    ))

    return results

