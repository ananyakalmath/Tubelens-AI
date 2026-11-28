"""
Per-image preprocessing pipeline: load -> validate -> grayscale -> resize ->
replicate to RGB -> validate -> save as lossless PNG.

Processes exactly one image at a time (never the whole dataset in memory)
and never raises out of `process_single_image` — every outcome, success or
failure, is captured in a `ProcessingResult` so a caller can process
thousands of rows in a simple loop without a single bad file aborting the
run.
"""

from __future__ import annotations

import cv2
import numpy as np
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional

from src.preprocessing.io import safe_load_image
from src.preprocessing.quality_checks import validate_original_array, validate_processed_array
from src.preprocessing.transforms import grayscale_to_rgb, resize_image, to_single_channel_grayscale
from src.utils.logging_utils import get_logger

logger = get_logger("src.preprocessing.pipeline", log_to_file=False)


@dataclass
class ProcessingResult:
    original_image_path: str
    processed_image_path: str      # empty string if processing failed
    filename: str
    binary_label: str
    class_name: str
    md5_hash: str
    duplicate_group_id: str
    source_folder: str
    original_width: Optional[int]
    original_height: Optional[int]
    processed_width: Optional[int]
    processed_height: Optional[int]
    channel_count: Optional[int]
    preprocessing_status: str      # "success" or "failed: <reason>"

    def as_dict(self) -> dict:
        return asdict(self)


def process_single_image(
    row: dict,
    dataset_root: Path,
    output_image_dir: Path,
    target_size: tuple[int, int],
    interpolation: str,
) -> ProcessingResult:
    """Process one manifest row end-to-end. Never raises.

    `row` is expected to have the columns written by the Prompt-4 split
    manifests: image_path, filename, binary_label, class_name, md5_hash,
    duplicate_group_id, source_folder.
    """
    original_rel_path = row["image_path"]  # e.g. "imgs/sick/s0001.png", relative to dataset_root
    source_path = dataset_root / original_rel_path

    base_fields = dict(
        original_image_path=original_rel_path,
        processed_image_path="",
        filename=row["filename"],
        binary_label=row["binary_label"],
        class_name=row["class_name"],
        md5_hash=row["md5_hash"],
        duplicate_group_id=row["duplicate_group_id"],
        source_folder=row["source_folder"],
        original_width=None, original_height=None,
        processed_width=None, processed_height=None,
        channel_count=None,
    )

    # ---- 1. Load ----
    loaded, load_error = safe_load_image(source_path)
    if loaded is None:
        logger.error("LOAD FAILED: %s (%s)", source_path, load_error)
        return ProcessingResult(**base_fields, preprocessing_status=f"failed: load_error: {load_error}")

    base_fields["original_width"] = loaded.original_width
    base_fields["original_height"] = loaded.original_height

    orig_check = validate_original_array(loaded.array)
    for w in orig_check.warnings:
        logger.warning("Original image quality warning for %s: %s", source_path, w)
    if orig_check.is_critical_failure:
        logger.error("ORIGINAL VALIDATION FAILED: %s (%s)", source_path, orig_check.critical_issues)
        return ProcessingResult(
            **base_fields,
            preprocessing_status=f"failed: original_validation: {'; '.join(orig_check.critical_issues)}",
        )

    # ---- 2. Channel handling: collapse to single grayscale channel ----
    try:
        gray = to_single_channel_grayscale(loaded.array)
    except ValueError as exc:
        logger.error("CHANNEL CONVERSION FAILED: %s (%s)", source_path, exc)
        return ProcessingResult(**base_fields, preprocessing_status=f"failed: channel_conversion: {exc}")

    # ---- 3. Resize (square-preserving; TBX11K images are already square) ----
    try:
        resized_gray = resize_image(gray, target_size=target_size, interpolation=interpolation)
    except Exception as exc:
        logger.error("RESIZE FAILED: %s (%s)", source_path, exc)
        return ProcessingResult(**base_fields, preprocessing_status=f"failed: resize_error: {exc}")

    # ---- 4. Replicate to 3-channel RGB ----
    try:
        rgb = grayscale_to_rgb(resized_gray)
    except ValueError as exc:
        logger.error("RGB REPLICATION FAILED: %s (%s)", source_path, exc)
        return ProcessingResult(**base_fields, preprocessing_status=f"failed: rgb_replication: {exc}")

    # ---- 5. Validate processed output ----
    proc_check = validate_processed_array(rgb, expected_size=target_size, expected_channels=3)
    for w in proc_check.warnings:
        logger.warning("Processed image quality warning for %s: %s", source_path, w)
    if proc_check.is_critical_failure:
        logger.error("PROCESSED VALIDATION FAILED: %s (%s)", source_path, proc_check.critical_issues)
        return ProcessingResult(
            **base_fields,
            preprocessing_status=f"failed: processed_validation: {'; '.join(proc_check.critical_issues)}",
        )

    h, w, c = rgb.shape
    base_fields["processed_width"] = w
    base_fields["processed_height"] = h
    base_fields["channel_count"] = c

    # ---- 6. Save as lossless PNG, preserving source_folder/filename layout ----
    processed_rel_path = f"{row['source_folder']}/{row['filename']}"
    dest_path = output_image_dir / processed_rel_path
    try:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        # cv2.imwrite expects BGR ordering; since R==G==B for our replicated
        # grayscale, channel order is irrelevant here, but convert explicitly
        # for correctness/documentation rather than relying on that symmetry.
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        ok = cv2.imwrite(str(dest_path), bgr)
        if not ok:
            raise IOError("cv2.imwrite returned False")
    except Exception as exc:
        logger.error("SAVE FAILED: %s -> %s (%s)", source_path, dest_path, exc)
        return ProcessingResult(**base_fields, preprocessing_status=f"failed: save_error: {exc}")

    base_fields["processed_image_path"] = processed_rel_path
    return ProcessingResult(**base_fields, preprocessing_status="success")
