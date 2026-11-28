"""
Image quality validation for the preprocessing pipeline.

Every check here returns findings instead of raising or silently dropping
an image — the caller (the pipeline) decides what to do, and every finding
is expected to be logged and reported, never discarded quietly.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class QualityCheckResult:
    critical_issues: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_critical_failure(self) -> bool:
        return len(self.critical_issues) > 0


def validate_original_array(arr: np.ndarray) -> QualityCheckResult:
    """Sanity-check an as-loaded image array before any processing.

    Critical: empty array, zero-sized dimension, or non-numeric dtype.
    Warning: suspiciously small dimensions (would not be expected for a
    chest X-ray but is not, by itself, proof of corruption).
    """
    result = QualityCheckResult()
    if arr is None or arr.size == 0:
        result.critical_issues.append("original image array is empty")
        return result
    if arr.ndim not in (2, 3):
        result.critical_issues.append(f"unexpected array ndim={arr.ndim}")
        return result
    h, w = arr.shape[:2]
    if h <= 0 or w <= 0:
        result.critical_issues.append(f"non-positive dimension: {w}x{h}")
    if h < 32 or w < 32:
        result.warnings.append(f"unexpectedly small original dimensions: {w}x{h}")
    if not np.issubdtype(arr.dtype, np.number):
        result.critical_issues.append(f"non-numeric dtype: {arr.dtype}")
    return result


def validate_processed_array(
    arr: np.ndarray, expected_size: tuple[int, int], expected_channels: int = 3,
) -> QualityCheckResult:
    """Validate a fully processed (resized, channel-converted) image array.

    Critical: wrong shape, wrong channel count, wrong dtype, out-of-range
    pixel values, or a completely empty/corrupted array.
    Warning: zero-variance ("blank") image — flagged, not rejected, since a
    legitimately very dark/uniform radiograph crop is not impossible, but
    this is unusual enough to be worth reporting rather than silently
    accepting.
    """
    result = QualityCheckResult()
    expected_w, expected_h = expected_size

    if arr is None or arr.size == 0:
        result.critical_issues.append("processed image array is empty")
        return result

    if arr.ndim != 3:
        result.critical_issues.append(f"expected a 3D (H,W,C) array, got ndim={arr.ndim}")
        return result

    h, w, c = arr.shape
    if (w, h) != (expected_w, expected_h):
        result.critical_issues.append(f"unexpected dimensions: got {w}x{h}, expected {expected_w}x{expected_h}")
    if c != expected_channels:
        result.critical_issues.append(f"unexpected channel count: got {c}, expected {expected_channels}")
    if arr.dtype != np.uint8:
        result.critical_issues.append(f"unexpected dtype: got {arr.dtype}, expected uint8")
    else:
        if arr.min() < 0 or arr.max() > 255:
            result.critical_issues.append(f"pixel values out of [0,255] range: min={arr.min()}, max={arr.max()}")

    if not result.is_critical_failure and arr.size > 0 and arr.std() == 0:
        result.warnings.append("processed image has zero pixel variance (completely uniform/blank)")

    if c == expected_channels == 3 and not result.is_critical_failure:
        if not np.array_equal(arr[..., 0], arr[..., 1]) or not np.array_equal(arr[..., 1], arr[..., 2]):
            result.warnings.append("RGB channels are not identical — expected replicated grayscale (R==G==B)")

    return result
