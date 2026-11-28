"""
Shared, verified label-derivation and split-membership helpers for TBX11K.

Extracted from the Prompt-2 inspection script (`scripts/inspect_tbx11k_dataset.py`)
so the same, already-verified logic can be reused by later audits (e.g.
`scripts/audit_deduplication.py`) instead of being redefined — a single
source of truth for "what label does this image get".
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from src.dataset.inventory import ImageRecord


def derive_image_label(record: ImageRecord, tb_xml_labels: dict[str, str]) -> str:
    """Derive an image-level label from folder + (for tb/) XML box categories.

    This function NEVER invents a label: health/sick get their folder-level
    label, tb/ images get the box-derived label if and only if an XML
    annotation exists for them, test/ images are explicitly "unlabeled_test"
    (ground truth not released), and extra/ images get a clearly-flagged
    *inferred* label from filename convention only.
    """
    if record.folder_category == "health":
        return "healthy"
    if record.folder_category == "sick":
        return "sick_non_tb"
    if record.folder_category == "tb":
        stem = Path(record.filename).stem
        return tb_xml_labels.get(stem, "no_xml_annotation_found")
    if record.folder_category == "test":
        return "unlabeled_test"
    if record.folder_category == "extra_mc_shenzhen":
        stem = Path(record.filename).stem
        suffix = stem.rsplit("_", 1)[-1] if "_" in stem else None
        if suffix == "0":
            return "normal_inferred"
        if suffix == "1":
            return "abnormal_tb_inferred"
        return "unknown_inferred"
    if record.folder_category == "extra_da_db":
        stem = Path(record.filename).stem.lower()
        if stem.startswith("p"):
            return "abnormal_tb_inferred"
        if stem.startswith("n"):
            return "normal_inferred"
        return "unknown_inferred"
    return "unmapped_folder"


# Positive / negative / excluded bucketing for the Active-TB-vs-Non-TB task,
# as verified in the Prompt-2 and Prompt-3 inspection reports. Kept here so
# every script that needs this mapping uses the identical, documented rule.
POSITIVE_LABELS = {"active_tb", "active_and_latent_tb"}
NEGATIVE_LABELS = {"healthy", "sick_non_tb"}
EXCLUDED_LABELS = {
    "latent_tb",
    "no_box_annotation",
    "unlabeled_test",
    "normal_inferred",
    "abnormal_tb_inferred",
    "unknown_inferred",
    "no_xml_annotation_found",
    "unmapped_folder",
    "unmapped_category_combination",
}

# Folder categories that constitute verified, labelled TBX11K data for the
# binary classification task — excludes test/ (no ground truth released) and
# extra/* (unverified, filename-inferred labels only). Shared by the Prompt-3
# audit script and the Prompt-4 split builder so both agree on exactly which
# folders are ever eligible for train/validation.
VERIFIED_LABELLED_FOLDERS = {"health", "sick", "tb"}


def classify_binary_task(label: str) -> str:
    """Map a verified image label to 'positive' / 'negative' / 'excluded'."""
    if label in POSITIVE_LABELS:
        return "positive"
    if label in NEGATIVE_LABELS:
        return "negative"
    return "excluded"


def build_split_membership(splits: dict[str, list[str]]) -> dict[str, list[str]]:
    """Return {imgs_relative_path: [split_name, ...]} — a path can be in several lists."""
    membership: dict[str, list[str]] = defaultdict(list)
    for split_name, paths in splits.items():
        for p in paths:
            membership[p].append(split_name)
    return membership


# The three mutually-informative "roles" a split list membership can imply.
# Only TBX11K_train/all_train => "train", TBX11K_val/all_val => "val", and
# all_test => "test" are used — the *_trainval lists are supersets by
# construction and are deliberately NOT treated as a fourth role.
TRAIN_LIST_NAMES = {"TBX11K_train", "all_train"}
VAL_LIST_NAMES = {"TBX11K_val", "all_val"}
TEST_LIST_NAMES = {"all_test"}


def roles_from_membership(membership: list[str]) -> set[str]:
    """Map a list of split-list names an image belongs to -> {'train','val','test'} roles."""
    roles: set[str] = set()
    member_set = set(membership)
    if member_set & TRAIN_LIST_NAMES:
        roles.add("train")
    if member_set & VAL_LIST_NAMES:
        roles.add("val")
    if member_set & TEST_LIST_NAMES:
        roles.add("test")
    return roles
