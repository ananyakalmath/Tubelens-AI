"""
Visual quality-check comparisons for the preprocessing pipeline.

Generates side-by-side original (512x512) vs. processed (224x224) image
figures for a small, reproducible sample spanning both splits and both
classes — purely for visual sanity-checking, no images are altered beyond
what the pipeline itself already produced.
"""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import pandas as pd

from src.utils.logging_utils import get_logger

logger = get_logger("src.preprocessing.visual_qc", log_to_file=False)


def _pick_samples(df: pd.DataFrame, n_per_class: int, seed: int) -> pd.DataFrame:
    success = df[df["preprocessing_status"] == "success"]
    rng = random.Random(seed)
    picked_idx = []
    for label in sorted(success["binary_label"].unique()):
        candidates = success[success["binary_label"] == label].index.tolist()
        rng.shuffle(candidates)
        picked_idx.extend(candidates[:n_per_class])
    return success.loc[picked_idx]


def generate_qc_visualizations(
    train_processed: pd.DataFrame,
    val_processed: pd.DataFrame,
    dataset_root: Path,
    output_image_dir: Path,
    qc_dir: Path,
    seed: int,
    n_per_class_per_split: int = 2,
) -> list[str]:
    """Save side-by-side original-vs-processed comparison figures.

    Picks up to `n_per_class_per_split` successfully-processed images per
    class (positive/negative) from each split, deterministically (fixed
    `seed`). Returns the list of saved file paths.
    """
    qc_dir.mkdir(parents=True, exist_ok=True)
    saved_files: list[str] = []

    for split_name, df, image_subdir in [
        ("train", train_processed, output_image_dir / "train"),
        ("val", val_processed, output_image_dir / "val"),
    ]:
        sample = _pick_samples(df, n_per_class_per_split, seed)
        for _, row in sample.iterrows():
            original_path = dataset_root / row["original_image_path"]
            processed_path = image_subdir / row["processed_image_path"]

            original_bgr = cv2.imread(str(original_path), cv2.IMREAD_COLOR)
            processed_bgr = cv2.imread(str(processed_path), cv2.IMREAD_COLOR)
            if original_bgr is None or processed_bgr is None:
                logger.warning("QC visualization skipped (could not re-read): %s / %s",
                                original_path, processed_path)
                continue
            original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)
            processed_rgb = cv2.cvtColor(processed_bgr, cv2.COLOR_BGR2RGB)

            fig, axes = plt.subplots(1, 2, figsize=(8, 4.5))
            axes[0].imshow(original_rgb)
            axes[0].set_title(f"Original {original_rgb.shape[1]}x{original_rgb.shape[0]}", fontsize=9)
            axes[0].axis("off")
            axes[1].imshow(processed_rgb)
            axes[1].set_title(f"Processed {processed_rgb.shape[1]}x{processed_rgb.shape[0]}", fontsize=9)
            axes[1].axis("off")
            fig.suptitle(
                f"{split_name} | {row['class_name']} ({row['binary_label']}) | {row['filename']}",
                fontsize=10,
            )
            fig.tight_layout()

            out_file = qc_dir / f"{split_name}__{row['binary_label']}__{Path(row['filename']).stem}.png"
            fig.savefig(out_file, dpi=120, bbox_inches="tight")
            plt.close(fig)
            saved_files.append(str(out_file))

    logger.info("Saved %d preprocessing QC visualization(s) -> %s", len(saved_files), qc_dir)
    return saved_files
