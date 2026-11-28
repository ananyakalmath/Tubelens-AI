"""
Unit tests for src/dataset/split_builder.py.

These tests use small, synthetic DataFrames rather than the real TBX11K
dataset, so they run fast and do not depend on data/raw/TBX11K/ being
present. They exercise the same functions the Prompt-4 split-construction
script relies on.
"""

from __future__ import annotations

import pandas as pd
import pytest

from src.dataset.split_builder import (
    ConflictingGroupLabelError,
    assign_duplicate_group_ids,
    evaluate_fold_quality,
    split_groups_stratified,
    verify_group_label_consistency,
)


def _make_df(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows)


def test_assign_duplicate_group_ids_is_deterministic():
    df = _make_df([
        {"image_path": "a.png", "md5_hash": "zzz"},
        {"image_path": "b.png", "md5_hash": "aaa"},
        {"image_path": "c.png", "md5_hash": "aaa"},  # duplicate of b
        {"image_path": "d.png", "md5_hash": "mmm"},
    ])
    out1 = assign_duplicate_group_ids(df)
    out2 = assign_duplicate_group_ids(df.sample(frac=1, random_state=0))  # shuffled row order

    # b and c share an md5 -> must share a group id
    gid_b = out1.loc[out1["image_path"] == "b.png", "duplicate_group_id"].iloc[0]
    gid_c = out1.loc[out1["image_path"] == "c.png", "duplicate_group_id"].iloc[0]
    assert gid_b == gid_c

    # group id assignment must not depend on row order
    map1 = dict(zip(out1["image_path"], out1["duplicate_group_id"]))
    map2 = dict(zip(out2["image_path"], out2["duplicate_group_id"]))
    assert map1 == map2

    # 3 distinct md5 values -> 3 distinct group ids total
    assert out1["duplicate_group_id"].nunique() == 3


def test_verify_group_label_consistency_passes_when_pure():
    df = _make_df([
        {"image_path": "a.png", "md5_hash": "aaa", "binary_label": "positive"},
        {"image_path": "b.png", "md5_hash": "aaa", "binary_label": "positive"},  # same group, same label
        {"image_path": "c.png", "md5_hash": "bbb", "binary_label": "negative"},
    ])
    df = assign_duplicate_group_ids(df)
    verify_group_label_consistency(df)  # should not raise


def test_verify_group_label_consistency_raises_on_conflict():
    df = _make_df([
        {"image_path": "a.png", "md5_hash": "aaa", "binary_label": "positive"},
        {"image_path": "b.png", "md5_hash": "aaa", "binary_label": "negative"},  # conflict!
    ])
    df = assign_duplicate_group_ids(df)
    with pytest.raises(ConflictingGroupLabelError) as exc_info:
        verify_group_label_consistency(df)
    conflicts = exc_info.value.args[0]
    assert len(conflicts) == 1
    assert set(conflicts[0]["labels_found"]) == {"negative", "positive"}


def _make_synthetic_eligible_pool(n_pos: int, n_neg: int, n_dup_groups: int, seed: int = 0) -> pd.DataFrame:
    """Build a synthetic eligible-pool DataFrame with a controllable number
    of 2-member duplicate groups among the negative class (mirrors the real
    TBX11K pool, where all duplicate groups are negative/sick)."""
    rows = []
    for i in range(n_pos):
        rows.append({
            "image_path": f"tb/pos_{i}.png", "filename": f"pos_{i}.png",
            "binary_label": "positive", "class_name": "active_tb",
            "md5_hash": f"pos_md5_{i}", "source_folder": "tb",
        })
    neg_idx = 0
    for g in range(n_dup_groups):
        md5 = f"dup_md5_{g}"
        for _ in range(2):
            rows.append({
                "image_path": f"sick/neg_{neg_idx}.png", "filename": f"neg_{neg_idx}.png",
                "binary_label": "negative", "class_name": "sick_non_tb",
                "md5_hash": md5, "source_folder": "sick",
            })
            neg_idx += 1
    while neg_idx < n_neg:
        rows.append({
            "image_path": f"sick/neg_{neg_idx}.png", "filename": f"neg_{neg_idx}.png",
            "binary_label": "negative", "class_name": "sick_non_tb",
            "md5_hash": f"neg_md5_{neg_idx}", "source_folder": "sick",
        })
        neg_idx += 1
    df = pd.DataFrame(rows)
    return assign_duplicate_group_ids(df)


def test_split_groups_stratified_never_splits_a_group():
    df = _make_synthetic_eligible_pool(n_pos=50, n_neg=200, n_dup_groups=20)
    train_df, val_df, quality = split_groups_stratified(df, train_frac=0.8, seed=42)

    # every image assigned exactly once
    all_paths = pd.concat([train_df["image_path"], val_df["image_path"]])
    assert all_paths.is_unique
    assert set(all_paths) == set(df["image_path"])

    # no duplicate group crosses the boundary
    train_groups = set(train_df["duplicate_group_id"])
    val_groups = set(val_df["duplicate_group_id"])
    assert train_groups.isdisjoint(val_groups)

    # roughly 80/20
    assert quality.achieved_val_fraction == pytest.approx(0.2, abs=0.03)


def test_split_groups_stratified_is_reproducible():
    df = _make_synthetic_eligible_pool(n_pos=50, n_neg=200, n_dup_groups=20)
    train1, val1, _ = split_groups_stratified(df, train_frac=0.8, seed=42)
    train2, val2, _ = split_groups_stratified(df, train_frac=0.8, seed=42)
    assert set(train1["image_path"]) == set(train2["image_path"])
    assert set(val1["image_path"]) == set(val2["image_path"])


def test_evaluate_fold_quality_flags_bad_ratio():
    class FakeQuality:
        achieved_val_fraction = 0.35  # far from target 0.2
        train_positive = 80
        val_positive = 20

    warnings = evaluate_fold_quality(FakeQuality(), target_train_frac=0.8, tolerance=0.02)
    assert warnings, "Expected a warning for a split far from the 80/20 target."


def test_evaluate_fold_quality_silent_when_on_target():
    class FakeQuality:
        achieved_val_fraction = 0.20
        train_positive = 80
        val_positive = 20

    warnings = evaluate_fold_quality(FakeQuality(), target_train_frac=0.8, tolerance=0.02)
    assert warnings == []
