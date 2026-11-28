"""
PyTorch Dataset for the Active-TB-vs-Non-TB Hybrid CNN-ViT classifier and
its CNN-only / ViT-only baselines (Phase 5).

Reads from the Phase-5 split manifests under
data/splits/tbx11k_binary_v1_with_test/{train,test}.csv and the UNCHANGED
data/splits/tbx11k_binary_v1/val.csv — never from data/raw/TBX11K/ directly.

Images are loaded from the ALREADY-PREPROCESSED 224x224 PNG tree
(data/processed/tbx11k_binary_v1/). That tree was built from the ORIGINAL
train/val split, so it only has two physical subtrees, "train/" and
"val/" — the new test.csv rows are former-train images and therefore live
under the "train/" physical subtree, not a "test/" one. Each row is
resolved by checking BOTH physical subtrees and requiring that the image
exist in EXACTLY one of them (fail loudly, never guess), rather than
assuming the manifest's split name matches a processed-data folder name.
"""

from __future__ import annotations

from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# Reuses the project's existing, already-justified augmentation.standard
# config verbatim (configs/config.yaml) rather than inventing a new policy.
# horizontal_flip is deliberately OMITTED: chest anatomy is not left/right
# symmetric for TB findings (same rationale as the U-Net pipeline).
TRAIN_AUGMENTATIONS = A.Compose([
    A.Rotate(limit=7, border_mode=cv2.BORDER_CONSTANT, fill=0, p=0.5),
    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.3),
    A.GaussNoise(std_range=(0.02, 0.08), p=0.2),
])


def resolve_processed_image_path(processed_dir: Path, source_folder: str, filename: str) -> Path:
    """Find `filename` under processed_dir/{train,val}/source_folder/,
    requiring it exist in exactly one of the two physical subtrees."""
    candidates = [processed_dir / "train" / source_folder / filename,
                  processed_dir / "val" / source_folder / filename]
    found = [c for c in candidates if c.is_file()]
    if len(found) == 0:
        raise FileNotFoundError(
            f"'{filename}' (source_folder={source_folder}) not found under either "
            f"{candidates[0].parent} or {candidates[1].parent}."
        )
    if len(found) > 1:
        raise RuntimeError(
            f"'{filename}' (source_folder={source_folder}) found in BOTH processed physical "
            f"subtrees — ambiguous, refusing to guess: {found}"
        )
    return found[0]


class ActiveTBClassifierDataset(Dataset):
    """One sample = (image tensor [3,H,W] float32, label tensor scalar
    float32 in {0.0, 1.0}, image_path string for traceability)."""

    def __init__(self, manifest_csv_path: str | Path, processed_dir: str | Path,
                 target_size: int = 224, augment: bool = False,
                 normalize_mean=(0.5, 0.5, 0.5), normalize_std=(0.5, 0.5, 0.5)):
        self.df = pd.read_csv(manifest_csv_path, dtype={"duplicate_group_id": str})
        if self.df.empty:
            raise ValueError(f"Manifest at {manifest_csv_path} has zero rows — nothing to load.")
        bad_labels = set(self.df["binary_label"].unique()) - {"positive", "negative"}
        if bad_labels:
            raise ValueError(f"Unexpected binary_label values in {manifest_csv_path}: {bad_labels}")

        processed_dir = Path(processed_dir)
        self._resolved_paths = [
            resolve_processed_image_path(processed_dir, row["source_folder"], row["filename"])
            for _, row in self.df.iterrows()
        ]

        self.target_size = target_size
        self.augment = augment
        self.normalize_mean = normalize_mean
        self.normalize_std = normalize_std

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> dict:
        row = self.df.iloc[idx]
        path = self._resolved_paths[idx]
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if image.shape[0] != self.target_size or image.shape[1] != self.target_size:
            image = cv2.resize(image, (self.target_size, self.target_size), interpolation=cv2.INTER_AREA)

        if self.augment:
            image = TRAIN_AUGMENTATIONS(image=image)["image"]

        image_tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1).float() / 255.0
        if self.normalize_mean is not None and self.normalize_std is not None:
            mean = torch.tensor(self.normalize_mean).view(3, 1, 1)
            std = torch.tensor(self.normalize_std).view(3, 1, 1)
            image_tensor = (image_tensor - mean) / std

        label = 1.0 if row["binary_label"] == "positive" else 0.0
        return {
            "image": image_tensor,
            "label": torch.tensor(label, dtype=torch.float32),
            "image_path": row["image_path"],
        }

    def positive_count(self) -> int:
        return int((self.df["binary_label"] == "positive").sum())

    def negative_count(self) -> int:
        return int((self.df["binary_label"] == "negative").sum())
