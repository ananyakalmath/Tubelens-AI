"""
Data-isolation and loading tests for the Phase-5 classifier dataset and
the new train/val/test manifests (Task 7). These tests DO depend on the
real repository files (the new split manifests and the already-preprocessed
224x224 image tree) rather than synthetic data, specifically because the
thing being verified — no leakage between splits, correct physical-path
resolution — is a property of those actual files, not of the code in
isolation. Skips gracefully if the expected artifacts are not present
(e.g. in a fresh checkout without data/raw/TBX11K/ downloaded).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.training.classifier_dataset import ActiveTBClassifierDataset, resolve_processed_image_path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPLIT_DIR = PROJECT_ROOT / "data" / "splits" / "tbx11k_binary_v1_with_test"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "tbx11k_binary_v1"
ORIGINAL_VAL = PROJECT_ROOT / "data" / "splits" / "tbx11k_binary_v1" / "val.csv"

requires_split = pytest.mark.skipif(
    not (SPLIT_DIR / "train.csv").is_file(), reason="Phase-5 split manifests not present"
)
requires_processed = pytest.mark.skipif(
    not PROCESSED_DIR.is_dir(), reason="Preprocessed 224x224 image tree not present"
)


@requires_split
def test_new_train_test_val_share_no_image_path():
    train = pd.read_csv(SPLIT_DIR / "train.csv")
    test = pd.read_csv(SPLIT_DIR / "test.csv")
    val = pd.read_csv(SPLIT_DIR / "val.csv")

    train_paths = set(train["image_path"])
    test_paths = set(test["image_path"])
    val_paths = set(val["image_path"])

    assert train_paths.isdisjoint(test_paths)
    assert train_paths.isdisjoint(val_paths)
    assert test_paths.isdisjoint(val_paths)


@requires_split
def test_new_train_test_val_share_no_duplicate_group():
    train = pd.read_csv(SPLIT_DIR / "train.csv", dtype={"duplicate_group_id": str})
    test = pd.read_csv(SPLIT_DIR / "test.csv", dtype={"duplicate_group_id": str})
    val = pd.read_csv(SPLIT_DIR / "val.csv", dtype={"duplicate_group_id": str})

    g_train = set(train["duplicate_group_id"])
    g_test = set(test["duplicate_group_id"])
    g_val = set(val["duplicate_group_id"])

    assert g_train.isdisjoint(g_test)
    assert g_train.isdisjoint(g_val)
    assert g_test.isdisjoint(g_val)


@requires_split
def test_val_manifest_is_byte_identical_to_original_validation_set():
    """Decision 1, requirement 5: the original validation assignments must
    be preserved exactly, not merely 'similar'."""
    new_val = pd.read_csv(SPLIT_DIR / "val.csv")
    orig_val = pd.read_csv(ORIGINAL_VAL)
    cols = ["image_path", "filename", "binary_label", "class_name", "md5_hash", "duplicate_group_id", "source_folder"]
    pd.testing.assert_frame_equal(
        new_val[cols].reset_index(drop=True), orig_val[cols].reset_index(drop=True)
    )


@requires_split
def test_test_set_was_never_part_of_original_validation_set():
    test = pd.read_csv(SPLIT_DIR / "test.csv")
    orig_val = pd.read_csv(ORIGINAL_VAL)
    assert set(test["image_path"]).isdisjoint(set(orig_val["image_path"]))


@requires_split
@requires_processed
def test_resolve_processed_image_path_finds_test_images_under_train_physical_subtree():
    """Test-set images are former-train images, so they must resolve under
    the processed 'train/' subtree, not a nonexistent 'test/' one."""
    test_df = pd.read_csv(SPLIT_DIR / "test.csv").head(5)
    for _, row in test_df.iterrows():
        resolved = resolve_processed_image_path(PROCESSED_DIR, row["source_folder"], row["filename"])
        assert resolved.is_file()
        assert resolved.parent.parent.name == "train"


@requires_split
@requires_processed
def test_dataset_loads_correct_shape_and_label():
    ds = ActiveTBClassifierDataset(SPLIT_DIR / "test.csv", PROCESSED_DIR, target_size=224, augment=False)
    assert len(ds) > 0
    sample = ds[0]
    assert sample["image"].shape == (3, 224, 224)
    assert sample["label"].item() in (0.0, 1.0)


@requires_split
@requires_processed
def test_dataset_positive_negative_counts_match_manifest():
    ds = ActiveTBClassifierDataset(SPLIT_DIR / "train.csv", PROCESSED_DIR, target_size=224, augment=False)
    df = pd.read_csv(SPLIT_DIR / "train.csv")
    assert ds.positive_count() == int((df["binary_label"] == "positive").sum())
    assert ds.negative_count() == int((df["binary_label"] == "negative").sum())
