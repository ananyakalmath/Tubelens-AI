"""
Split-list parsing and leakage checks for TBX11K.

The dataset ships plain-text list files under lists/ (one relative image
path per line). This module reads them as-is — no splits are invented or
modified — and provides overlap/leakage checks between them.
"""

from __future__ import annotations

from pathlib import Path

from src.dataset.tbx11k_constants import SPLIT_LIST_FILES
from src.utils.logging_utils import get_logger

logger = get_logger("src.dataset.splits", log_to_file=False)


def load_split_lists(dataset_root: Path) -> dict[str, list[str]]:
    """Return {split_name: [relative_image_paths...]} read verbatim from lists/."""
    splits: dict[str, list[str]] = {}
    for split_name, rel_path in SPLIT_LIST_FILES.items():
        list_path = dataset_root / rel_path
        if not list_path.is_file():
            logger.warning("Expected split list missing: %s", list_path)
            splits[split_name] = []
            continue
        with open(list_path, "r") as f:
            lines = [line.strip() for line in f if line.strip()]
        splits[split_name] = lines
        logger.info("Loaded split '%s': %d entries from %s", split_name, len(lines), list_path)
    return splits


def check_split_overlaps(splits: dict[str, list[str]]) -> dict[str, list[str]]:
    """Return the filename overlap between every pair of DISJOINT-intended splits.

    Only checks pairs that are supposed to be mutually exclusive (train vs
    val, train vs test, val vs test) — trainval lists are supersets of
    train+val by construction and are intentionally excluded here.
    """
    disjoint_pairs = [
        ("TBX11K_train", "TBX11K_val"),
        ("TBX11K_train", "all_test"),
        ("TBX11K_val", "all_test"),
        ("all_train", "all_val"),
        ("all_train", "all_test"),
        ("all_val", "all_test"),
    ]
    overlaps: dict[str, list[str]] = {}
    for a, b in disjoint_pairs:
        set_a, set_b = set(splits.get(a, [])), set(splits.get(b, []))
        shared = sorted(set_a & set_b)
        key = f"{a}__vs__{b}"
        overlaps[key] = shared
        if shared:
            logger.warning("Filename overlap between %s and %s: %d entries", a, b, len(shared))
        else:
            logger.info("No filename overlap between %s and %s.", a, b)
    return overlaps


def check_duplicate_content_across_splits(
    splits: dict[str, list[str]], md5_by_relpath: dict[str, str]
) -> list[dict]:
    """Flag images in disjoint splits that are BYTE-IDENTICAL despite different filenames.

    `md5_by_relpath` should map a relative path exactly as it appears in the
    list files (e.g. "tb/tb0660.png") to its MD5 hash from the image
    inventory. This catches leakage that a filename-only overlap check
    would miss (e.g. the same raw file duplicated under two names).
    """
    disjoint_pairs = [
        ("TBX11K_train", "TBX11K_val"),
        ("all_train", "all_val"),
        ("all_train", "all_test"),
        ("all_val", "all_test"),
    ]
    issues: list[dict] = []
    for a, b in disjoint_pairs:
        hashes_a = {md5_by_relpath[p]: p for p in splits.get(a, []) if p in md5_by_relpath}
        for p_b in splits.get(b, []):
            h_b = md5_by_relpath.get(p_b)
            if h_b in hashes_a:
                issues.append({
                    "split_a": a, "path_a": hashes_a[h_b],
                    "split_b": b, "path_b": p_b,
                    "md5": h_b,
                })
    if issues:
        logger.warning("Found %d byte-identical duplicate(s) across disjoint splits.", len(issues))
    return issues
