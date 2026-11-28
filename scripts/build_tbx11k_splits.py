#!/usr/bin/env python3
"""
Build leakage-safe, group-aware, class-stratified TBX11K train/validation
manifests — Prompt 4.

Reads the TBX11K dataset READ-ONLY (images, XML annotations, official split
lists are only used to re-derive verified labels; they are never modified).
Writes new manifest files under `data/splits/tbx11k_binary_v1/`. Does not
touch `data/raw/TBX11K/` in any way, does not create processed images, and
does not train anything.

Pipeline:
  1. Re-build the image inventory and verified labels from scratch (does not
     trust any previously-written CSV — re-reads the actual dataset files),
     exactly as in Prompt 2/3.
  2. Build the eligible pool (health/sick/tb, positive/negative only).
  3. Assign stable duplicate-group IDs from MD5 hashes.
  4. Verify every group is label-pure; STOP if not (see
     `src.dataset.split_builder.ConflictingGroupLabelError`).
  5. Group-aware, class-stratified 80/20 split via StratifiedGroupKFold.
  6. Write train.csv / val.csv / split_manifest.json.
  7. Independently re-validate the WRITTEN files (re-reads them from disk)
     against 9 checks; write split_validation_report.txt. If any critical
     check fails, the script exits non-zero and does NOT claim success.

Usage:
    python scripts/build_tbx11k_splits.py [--config configs/config.yaml]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.annotations import parse_xml_dir  # noqa: E402
from src.dataset.inventory import build_image_inventory  # noqa: E402
from src.dataset.labels import classify_binary_task, derive_image_label  # noqa: E402
from src.dataset.split_builder import (  # noqa: E402
    ConflictingGroupLabelError,
    assign_duplicate_group_ids,
    build_eligible_dataframe,
    evaluate_fold_quality,
    split_groups_stratified,
    validate_split,
    verify_group_label_consistency,
)
from src.utils.config import load_config, resolve_path  # noqa: E402
from src.utils.logging_utils import get_logger  # noqa: E402
from src.utils.reproducibility import set_seed  # noqa: E402

logger = get_logger("build_tbx11k_splits")

SPLIT_VERSION = "tbx11k_binary_v1"
OUTPUT_DIR = PROJECT_ROOT / "data" / "splits" / SPLIT_VERSION
MANIFEST_COLUMNS = [
    "image_path", "filename", "binary_label", "class_name",
    "md5_hash", "duplicate_group_id", "source_folder",
]


def _write_failure_report(reason: str, detail: str) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT_DIR / "split_validation_report.txt"
    lines = [
        "=" * 80,
        "SPLIT CONSTRUCTION FAILED — DO NOT USE",
        "=" * 80,
        f"Reason: {reason}",
        "",
        detail,
        "",
        "No train.csv / val.csv / split_manifest.json were written as a result "
        "of this failure (or, if already present from a prior successful run, "
        "they do NOT correspond to this run and should not be trusted until "
        "the underlying issue is fixed and this script is re-run successfully).",
    ]
    report_path.write_text("\n".join(lines))
    logger.error("Wrote failure report -> %s", report_path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None)
    parser.add_argument("--train-frac", type=float, default=0.8)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed = cfg["project"]["seed"]
    set_seed(seed, deterministic=cfg["project"].get("deterministic", True))

    dataset_root = resolve_path(cfg["dataset"]["root_dir"])
    if not dataset_root.is_dir():
        logger.error("Dataset root not found: %s", dataset_root)
        return 1

    logger.info("=== Step 1/6: Re-deriving image inventory and labels (read-only) ===")
    records = build_image_inventory(dataset_root)
    xml_annotations = parse_xml_dir(dataset_root / "annotations" / "xml")
    tb_label_by_stem = {stem: ann.image_label for stem, ann in xml_annotations.items()}
    labels = {r.imgs_relative_path: derive_image_label(r, tb_label_by_stem) for r in records}

    logger.info("=== Step 2/6: Building eligible pool ===")
    eligible_df = build_eligible_dataframe(records, labels)
    n_pos = int((eligible_df["binary_label"] == "positive").sum())
    n_neg = int((eligible_df["binary_label"] == "negative").sum())
    logger.info(
        "Freshly verified eligible pool: %d images (positive=%d, negative=%d). "
        "(Prompt 3 reported 8260/660/7600 — comparing against freshly recomputed numbers, not trusting them blindly.)",
        len(eligible_df), n_pos, n_neg,
    )
    if len(eligible_df) != 8260 or n_pos != 660 or n_neg != 7600:
        logger.warning(
            "Freshly computed eligible-pool counts (%d total, pos=%d, neg=%d) DIFFER from the "
            "previously reported 8260/660/7600 — proceeding with the freshly verified numbers, "
            "but this discrepancy must be investigated before trusting the split.",
            len(eligible_df), n_pos, n_neg,
        )

    logger.info("=== Step 3/6: Assigning duplicate group IDs ===")
    eligible_df = assign_duplicate_group_ids(eligible_df)
    n_groups = eligible_df["duplicate_group_id"].nunique()

    logger.info("=== Step 4/6: Verifying group label purity ===")
    try:
        verify_group_label_consistency(eligible_df)
    except ConflictingGroupLabelError as exc:
        _write_failure_report(
            "Conflicting positive/negative labels found within one or more MD5 duplicate groups.",
            json.dumps(exc.args[0], indent=2, default=str),
        )
        print("CRITICAL: conflicting-label duplicate group(s) found — stopping. See "
              f"{OUTPUT_DIR / 'split_validation_report.txt'}")
        return 1

    logger.info("=== Step 5/6: Group-aware, class-stratified split (train_frac=%.2f, seed=%d) ===",
                args.train_frac, seed)
    train_df, val_df, quality = split_groups_stratified(eligible_df, train_frac=args.train_frac, seed=seed)
    quality_warnings = evaluate_fold_quality(quality, target_train_frac=args.train_frac)
    for w in quality_warnings:
        logger.warning(w)

    logger.info("=== Step 6/6: Writing manifests and validating ===")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    train_path = OUTPUT_DIR / "train.csv"
    val_path = OUTPUT_DIR / "val.csv"
    train_df[MANIFEST_COLUMNS].to_csv(train_path, index=False)
    val_df[MANIFEST_COLUMNS].to_csv(val_path, index=False)
    logger.info("Wrote %d train rows -> %s", len(train_df), train_path)
    logger.info("Wrote %d val rows -> %s", len(val_df), val_path)

    # Excluded-category breakdown, recomputed fresh from `labels` (not from any prior report).
    excluded_counter: dict[str, int] = {}
    for r in records:
        cls = labels[r.imgs_relative_path]
        bucket = classify_binary_task(cls)
        if bucket == "excluded":
            excluded_counter[cls] = excluded_counter.get(cls, 0) + 1

    manifest = {
        "dataset_name": "TBX11K",
        "split_version": SPLIT_VERSION,
        "dataset_root": str(dataset_root),
        "split_strategy": (
            "Group-aware, class-stratified split via sklearn.model_selection.StratifiedGroupKFold "
            f"(n_splits={quality.n_splits}, shuffle=True, random_state={seed}); fold index "
            f"{quality.val_fold_index} used as validation, remaining folds concatenated as training. "
            "Groups are MD5-hash duplicate groups over the eligible pool (health/sick/tb folders, "
            "verified positive/negative labels only) — no duplicate group is ever split across "
            "train and validation."
        ),
        "random_seed": seed,
        "total_eligible_images": len(eligible_df),
        "train_image_count": len(train_df),
        "val_image_count": len(val_df),
        "train_positive_count": quality.train_positive,
        "train_negative_count": quality.train_negative,
        "val_positive_count": quality.val_positive,
        "val_negative_count": quality.val_negative,
        "duplicate_group_count": int(n_groups),
        "excluded_categories": {
            "latent_tb": {"count": excluded_counter.get("latent_tb", 0),
                          "reason": "Latent-only TB; radiologically distinct from both target classes."},
            "no_box_annotation": {"count": excluded_counter.get("no_box_annotation", 0),
                                   "reason": "tb/ image with no bounding box — ambiguous, not assumed negative."},
            "unlabeled_test": {"count": excluded_counter.get("unlabeled_test", 0),
                                "reason": "Blind test set; no ground truth released; excluded entirely."},
            "normal_inferred": {"count": excluded_counter.get("normal_inferred", 0),
                                 "reason": "extra/* image; label inferred from filename only, unverified."},
            "abnormal_tb_inferred": {"count": excluded_counter.get("abnormal_tb_inferred", 0),
                                      "reason": "extra/* image; TB status inferred from filename only, "
                                                "active/latent unknown, unverified."},
        },
        "class_proportions": {
            "eligible_pool": {"positive": n_pos / len(eligible_df), "negative": n_neg / len(eligible_df)},
            "train": {
                "positive": quality.train_positive / len(train_df),
                "negative": quality.train_negative / len(train_df),
            },
            "val": {
                "positive": quality.val_positive / len(val_df),
                "negative": quality.val_negative / len(val_df),
            },
        },
        "achieved_train_fraction": 1 - quality.achieved_val_fraction,
        "achieved_val_fraction": quality.achieved_val_fraction,
        "quality_warnings": quality_warnings,
        "generation_timestamp_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = OUTPUT_DIR / "split_manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Wrote manifest -> %s", manifest_path)

    # ---- Independent, from-disk validation (Task 6) ----
    logger.info("Re-reading written CSVs from disk for independent validation ...")
    train_df_reloaded = pd.read_csv(train_path, dtype={"duplicate_group_id": str})
    val_df_reloaded = pd.read_csv(val_path, dtype={"duplicate_group_id": str})

    results = validate_split(
        train_df_reloaded, val_df_reloaded, eligible_df, records, dataset_root, seed,
        train_frac=args.train_frac,
    )

    report_lines = []
    report_lines.append("=" * 80)
    report_lines.append("SPLIT VALIDATION REPORT — tbx11k_binary_v1")
    report_lines.append("=" * 80)
    report_lines.append(f"Generated: {manifest['generation_timestamp_utc']}")
    report_lines.append(f"Total images assigned: {len(train_df_reloaded) + len(val_df_reloaded)} "
                         f"(train={len(train_df_reloaded)}, val={len(val_df_reloaded)})")
    report_lines.append(f"Class distribution -- train: positive={quality.train_positive}, "
                         f"negative={quality.train_negative}; val: positive={quality.val_positive}, "
                         f"negative={quality.val_negative}")
    actual_ratio = len(train_df_reloaded) / max(1, (len(train_df_reloaded) + len(val_df_reloaded)))
    report_lines.append(f"Actual train:val ratio: {actual_ratio:.4f} : {1-actual_ratio:.4f} "
                         f"(target {args.train_frac:.2f} : {1-args.train_frac:.2f})")
    if quality_warnings:
        report_lines.append("Quality warnings (ratio/balance deviation beyond tolerance):")
        for w in quality_warnings:
            report_lines.append(f"  - {w}")
    else:
        report_lines.append("No quality warnings — achieved ratio/balance within tolerance of target.")
    report_lines.append("")
    report_lines.append("-- Automated checks (Task 6) --")
    all_critical_passed = True
    for res in results:
        status = "PASS" if res.passed else "FAIL"
        if res.critical and not res.passed:
            all_critical_passed = False
        report_lines.append(f"  [{status}] {res.check}: {res.detail}")
    report_lines.append("")
    final_status = "SUCCESS — split is valid and leakage-safe." if all_critical_passed else \
        "FAILURE — one or more critical checks failed. DO NOT use this split."
    report_lines.append(f"FINAL VERIFICATION STATUS: {final_status}")
    report_lines.append("=" * 80)

    report_path = OUTPUT_DIR / "split_validation_report.txt"
    report_path.write_text("\n".join(report_lines))
    logger.info("Wrote validation report -> %s", report_path)
    print("\n".join(report_lines))

    if not all_critical_passed:
        logger.error("One or more CRITICAL validation checks failed. Not declaring success.")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
