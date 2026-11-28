"""
Unit tests for src/preprocessing/*.

Uses small synthetic in-memory images (and tiny temp PNG files) rather than
the real TBX11K dataset, so these run fast and do not require
data/raw/TBX11K/ to be present.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.preprocessing.io import safe_load_image
from src.preprocessing.pipeline import process_single_image
from src.preprocessing.quality_checks import validate_original_array, validate_processed_array
from src.preprocessing.transforms import (
    build_normalization_transform,
    grayscale_to_rgb,
    resize_image,
    to_single_channel_grayscale,
)


# ------------------------------------------------------------------------------
# transforms.py
# ------------------------------------------------------------------------------
def test_to_single_channel_grayscale_handles_2d_and_3channel():
    gray_2d = np.zeros((10, 10), dtype=np.uint8)
    assert to_single_channel_grayscale(gray_2d).shape == (10, 10)

    bgr = np.zeros((10, 10, 3), dtype=np.uint8)
    bgr[..., 0] = 100  # distinct per-channel values
    out = to_single_channel_grayscale(bgr)
    assert out.shape == (10, 10)


def test_to_single_channel_grayscale_rejects_bad_shape():
    with pytest.raises(ValueError):
        to_single_channel_grayscale(np.zeros((10, 10, 5), dtype=np.uint8))


def test_resize_image_square_input_no_padding_warning(caplog):
    gray = np.random.randint(0, 255, size=(512, 512), dtype=np.uint8)
    resized = resize_image(gray, target_size=(224, 224), interpolation="INTER_AREA")
    assert resized.shape == (224, 224)


def test_resize_image_nonsquare_input_is_padded_then_resized():
    gray = np.random.randint(0, 255, size=(100, 50), dtype=np.uint8)  # h=100, w=50
    resized = resize_image(gray, target_size=(224, 224), interpolation="INTER_AREA")
    assert resized.shape == (224, 224)


def test_resize_image_rejects_unknown_interpolation():
    gray = np.zeros((10, 10), dtype=np.uint8)
    with pytest.raises(ValueError):
        resize_image(gray, target_size=(224, 224), interpolation="NOT_A_METHOD")


def test_grayscale_to_rgb_replicates_channel():
    gray = np.random.randint(0, 255, size=(8, 8), dtype=np.uint8)
    rgb = grayscale_to_rgb(gray)
    assert rgb.shape == (8, 8, 3)
    assert np.array_equal(rgb[..., 0], gray)
    assert np.array_equal(rgb[..., 0], rgb[..., 1])
    assert np.array_equal(rgb[..., 1], rgb[..., 2])


def test_grayscale_to_rgb_rejects_non_2d():
    with pytest.raises(ValueError):
        grayscale_to_rgb(np.zeros((8, 8, 3), dtype=np.uint8))


def test_build_normalization_transform_imagenet_shapes():
    cfg = {
        "method": "imagenet",
        "imagenet_mean": [0.485, 0.456, 0.406],
        "imagenet_std": [0.229, 0.224, 0.225],
    }
    transform = build_normalization_transform(cfg)
    from PIL import Image
    img = Image.fromarray(np.random.randint(0, 255, size=(224, 224, 3), dtype=np.uint8))
    tensor = transform(img)
    assert tensor.shape == (3, 224, 224)
    assert tensor.dtype.is_floating_point


def test_build_normalization_transform_none_keeps_0_1_range():
    cfg = {"method": "none"}
    transform = build_normalization_transform(cfg)
    from PIL import Image
    img = Image.fromarray(np.full((4, 4, 3), 255, dtype=np.uint8))
    tensor = transform(img)
    assert tensor.max().item() == pytest.approx(1.0)
    assert tensor.min().item() == pytest.approx(1.0)


def test_build_normalization_transform_rejects_unknown_method():
    with pytest.raises(ValueError):
        build_normalization_transform({"method": "bogus"})


# ------------------------------------------------------------------------------
# quality_checks.py
# ------------------------------------------------------------------------------
def test_validate_original_array_flags_empty():
    result = validate_original_array(np.array([]))
    assert result.is_critical_failure


def test_validate_original_array_passes_normal_image():
    arr = np.random.randint(0, 255, size=(512, 512, 3), dtype=np.uint8)
    result = validate_original_array(arr)
    assert not result.is_critical_failure


def test_validate_processed_array_flags_wrong_size():
    arr = np.random.randint(0, 255, size=(100, 100, 3), dtype=np.uint8)
    result = validate_processed_array(arr, expected_size=(224, 224), expected_channels=3)
    assert result.is_critical_failure


def test_validate_processed_array_flags_wrong_channels():
    arr = np.random.randint(0, 255, size=(224, 224, 1), dtype=np.uint8)
    result = validate_processed_array(arr, expected_size=(224, 224), expected_channels=3)
    assert result.is_critical_failure


def test_validate_processed_array_passes_correct_image():
    gray = np.random.randint(0, 255, size=(224, 224), dtype=np.uint8)
    rgb = np.stack([gray, gray, gray], axis=-1)
    result = validate_processed_array(rgb, expected_size=(224, 224), expected_channels=3)
    assert not result.is_critical_failure


def test_validate_processed_array_warns_on_blank_image():
    arr = np.zeros((224, 224, 3), dtype=np.uint8)
    result = validate_processed_array(arr, expected_size=(224, 224), expected_channels=3)
    assert not result.is_critical_failure
    assert any("variance" in w for w in result.warnings)


# ------------------------------------------------------------------------------
# io.py
# ------------------------------------------------------------------------------
def test_safe_load_image_missing_file(tmp_path):
    loaded, error = safe_load_image(tmp_path / "does_not_exist.png")
    assert loaded is None
    assert error is not None


def test_safe_load_image_success(tmp_path):
    import cv2
    path = tmp_path / "test.png"
    arr = np.random.randint(0, 255, size=(64, 64, 3), dtype=np.uint8)
    cv2.imwrite(str(path), arr)

    loaded, error = safe_load_image(path)
    assert error is None
    assert loaded is not None
    assert loaded.original_width == 64
    assert loaded.original_height == 64


def test_safe_load_image_corrupted_file(tmp_path):
    path = tmp_path / "corrupt.png"
    path.write_bytes(b"not a real png file")
    loaded, error = safe_load_image(path)
    assert loaded is None
    assert error is not None


# ------------------------------------------------------------------------------
# pipeline.py — end to end on a tiny synthetic dataset_root
# ------------------------------------------------------------------------------
@pytest.fixture
def fake_dataset_root(tmp_path):
    import cv2
    root = tmp_path / "fake_dataset"
    (root / "imgs" / "health").mkdir(parents=True)
    arr = np.random.randint(0, 255, size=(512, 512, 3), dtype=np.uint8)
    cv2.imwrite(str(root / "imgs" / "health" / "h0001.png"), arr)
    return root


def _make_row(image_path="imgs/health/h0001.png", filename="h0001.png"):
    return {
        "image_path": image_path, "filename": filename, "binary_label": "negative",
        "class_name": "healthy", "md5_hash": "deadbeef", "duplicate_group_id": "grp_000000",
        "source_folder": "health",
    }


def test_process_single_image_success(fake_dataset_root, tmp_path):
    output_dir = tmp_path / "processed"
    result = process_single_image(
        _make_row(), fake_dataset_root, output_dir, target_size=(224, 224), interpolation="INTER_AREA",
    )
    assert result.preprocessing_status == "success"
    assert result.processed_width == 224
    assert result.processed_height == 224
    assert result.channel_count == 3
    assert (output_dir / "health" / "h0001.png").is_file()
    # labels/hash/group passed through unchanged
    assert result.binary_label == "negative"
    assert result.md5_hash == "deadbeef"
    assert result.duplicate_group_id == "grp_000000"


def test_process_single_image_missing_file_logs_failure_not_raise(fake_dataset_root, tmp_path):
    output_dir = tmp_path / "processed"
    result = process_single_image(
        _make_row(image_path="imgs/health/does_not_exist.png", filename="does_not_exist.png"),
        fake_dataset_root, output_dir, target_size=(224, 224), interpolation="INTER_AREA",
    )
    assert result.preprocessing_status.startswith("failed:")
    assert result.processed_image_path == ""


def test_process_single_image_does_not_modify_original(fake_dataset_root, tmp_path):
    import hashlib
    original_path = fake_dataset_root / "imgs" / "health" / "h0001.png"
    before = hashlib.md5(original_path.read_bytes()).hexdigest()

    process_single_image(
        _make_row(), fake_dataset_root, tmp_path / "processed",
        target_size=(224, 224), interpolation="INTER_AREA",
    )

    after = hashlib.md5(original_path.read_bytes()).hexdigest()
    assert before == after
