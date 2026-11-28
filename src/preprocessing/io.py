"""
Safe image loading for the preprocessing pipeline.

Wraps OpenCV image reads so a single corrupted/unreadable file never crashes
a run over thousands of images — every call returns a result object instead
of raising, and the caller decides how to log/report a failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from src.utils.logging_utils import get_logger

logger = get_logger("src.preprocessing.io", log_to_file=False)


@dataclass
class LoadedImage:
    array: np.ndarray            # as read, BGR or BGRA or single-channel, dtype as stored on disk
    original_width: int
    original_height: int
    original_channel_count: int  # channels in the file AS STORED (before any conversion)


def safe_load_image(path: Path) -> tuple[Optional[LoadedImage], Optional[str]]:
    """Load an image file for preprocessing.

    Returns (LoadedImage, None) on success, or (None, error_message) on any
    failure — missing file, unreadable/corrupted file, or an unexpected
    decode error. Never raises.
    """
    if not path.is_file():
        return None, f"file does not exist: {path}"

    try:
        # IMREAD_UNCHANGED preserves the image's actual stored channel count
        # (so we can honestly report "original channel format" rather than
        # forcing a 3-channel read before we've even inspected it).
        arr = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    except Exception as exc:  # pragma: no cover - defensive, cv2 normally returns None instead of raising
        return None, f"unexpected exception while reading image: {exc}"

    if arr is None:
        return None, "cv2.imread returned None (file missing, unreadable, or not a decodable image)"
    if arr.size == 0:
        return None, "decoded image array is empty"

    if arr.ndim == 2:
        height, width = arr.shape
        channels = 1
    elif arr.ndim == 3:
        height, width, channels = arr.shape
    else:  # pragma: no cover - not expected for 2D image formats
        return None, f"unexpected array ndim={arr.ndim}, shape={arr.shape}"

    return LoadedImage(
        array=arr, original_width=width, original_height=height, original_channel_count=channels,
    ), None
