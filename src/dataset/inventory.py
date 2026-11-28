"""
Image inventory building for the TBX11K dataset.

Walks the on-disk image folders, and for each image file records basic
metadata (dimensions, color mode, format, file hash) needed for the dataset
inspection report. Images are processed one at a time — never all loaded
into memory together — to keep this safe to run on the full ~12k-image
release.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator, Optional

from PIL import Image, UnidentifiedImageError

from src.dataset.tbx11k_constants import IMAGE_FOLDERS, VALID_IMAGE_EXTENSIONS
from src.utils.logging_utils import get_logger

logger = get_logger("src.dataset.inventory", log_to_file=False)


@dataclass
class ImageRecord:
    folder_category: str          # key from IMAGE_FOLDERS, e.g. "health", "tb"
    relative_path: str            # path relative to data/raw/TBX11K/
    imgs_relative_path: str       # path relative to data/raw/TBX11K/imgs/ —
                                   # this is the exact string format used by
                                   # lists/*.txt and the COCO json "file_name"
                                   # field, e.g. "tb/tb0005.png"
    filename: str
    width: Optional[int]
    height: Optional[int]
    mode: Optional[str]           # PIL mode, e.g. "RGB", "L"
    format: Optional[str]         # PIL format, e.g. "PNG", "JPEG"
    file_size_bytes: int
    md5: Optional[str]
    is_grayscale_content: Optional[bool]  # True if all channels identical (R==G==B)
    is_corrupted: bool
    error_message: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _md5_of_file(path: Path, chunk_size: int = 1 << 16) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def _inspect_single_image(path: Path, folder_category: str, dataset_root: Path) -> ImageRecord:
    """Open, fully decode, and hash a single image file; never raises."""
    relative_path = str(path.relative_to(dataset_root))
    imgs_relative_path = str(path.relative_to(dataset_root / "imgs"))
    file_size = path.stat().st_size

    try:
        md5 = _md5_of_file(path)
    except OSError as exc:
        logger.warning("Could not read file for hashing: %s (%s)", path, exc)
        md5 = None

    try:
        with Image.open(path) as im:
            im.load()  # force full decode so truncated/corrupt files are caught here
            width, height = im.size
            mode = im.mode
            fmt = im.format
            is_grayscale_content: Optional[bool] = None
            if mode == "RGB":
                try:
                    import numpy as np

                    arr = np.asarray(im)
                    is_grayscale_content = bool(
                        (arr[..., 0] == arr[..., 1]).all() and (arr[..., 1] == arr[..., 2]).all()
                    )
                except Exception as exc:  # pragma: no cover - diagnostic only
                    logger.debug("Grayscale-content check failed for %s: %s", path, exc)
            elif mode in ("L", "1"):
                is_grayscale_content = True

        return ImageRecord(
            folder_category=folder_category,
            relative_path=relative_path,
            imgs_relative_path=imgs_relative_path,
            filename=path.name,
            width=width,
            height=height,
            mode=mode,
            format=fmt,
            file_size_bytes=file_size,
            md5=md5,
            is_grayscale_content=is_grayscale_content,
            is_corrupted=False,
        )
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        logger.error("Corrupted or unreadable image: %s (%s)", path, exc)
        return ImageRecord(
            folder_category=folder_category,
            relative_path=relative_path,
            imgs_relative_path=imgs_relative_path,
            filename=path.name,
            width=None,
            height=None,
            mode=None,
            format=None,
            file_size_bytes=file_size,
            md5=md5,
            is_grayscale_content=None,
            is_corrupted=True,
            error_message=str(exc),
        )


def iter_image_paths(dataset_root: Path) -> Iterator[tuple[Path, str]]:
    """Yield (path, folder_category) for every image file under IMAGE_FOLDERS."""
    for category, rel_folder in IMAGE_FOLDERS.items():
        folder = dataset_root / rel_folder
        if not folder.is_dir():
            logger.warning("Expected image folder missing: %s", folder)
            continue
        for path in sorted(folder.rglob("*")):
            if path.is_file() and path.suffix.lower() in VALID_IMAGE_EXTENSIONS:
                yield path, category


def build_image_inventory(dataset_root: Path) -> list[ImageRecord]:
    """Walk every known image folder and build one ImageRecord per file."""
    records: list[ImageRecord] = []
    for path, category in iter_image_paths(dataset_root):
        records.append(_inspect_single_image(path, category, dataset_root))
    logger.info("Built image inventory: %d files inspected.", len(records))
    return records
