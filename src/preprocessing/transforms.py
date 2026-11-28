"""
Deterministic image transforms for the TBX11K preprocessing pipeline.

Two distinct kinds of transform live here, and they are NEVER mixed:

  1. "Saved-file" transforms (`to_single_channel_grayscale`, `resize_image`,
     `grayscale_to_rgb`) — applied once, their output is written to a
     lossless PNG on disk as plain uint8 pixel values in [0, 255]. No
     normalization is ever part of this path.

  2. "Load-time" transforms (`build_normalization_transform`) — a
     torchvision transform built from config, meant to be applied by a
     future training/inference data loader when it reads a processed PNG
     back in. It is never applied here and never baked into a saved file.
"""

from __future__ import annotations

import cv2
import numpy as np
import torch
from torchvision import transforms as T

from src.utils.logging_utils import get_logger

logger = get_logger("src.preprocessing.transforms", log_to_file=False)

# Documented interpolation choices. INTER_AREA is the OpenCV-recommended
# method for shrinking images (our case: 512x512 -> 224x224) — it resamples
# by pixel-area relation, which avoids the moire/aliasing artifacts that
# INTER_LINEAR or INTER_NEAREST can introduce on fine radiographic texture
# when downsampling. INTER_LINEAR/INTER_CUBIC are offered for completeness
# (e.g. if this function is ever reused for upsampling) but are not the
# default for this pipeline.
_INTERPOLATION_MAP = {
    "INTER_AREA": cv2.INTER_AREA,
    "INTER_LINEAR": cv2.INTER_LINEAR,
    "INTER_CUBIC": cv2.INTER_CUBIC,
    "INTER_NEAREST": cv2.INTER_NEAREST,
}


def to_single_channel_grayscale(arr: np.ndarray) -> np.ndarray:
    """Collapse an as-loaded image array to a single grayscale channel.

    Handles every channel layout OpenCV's IMREAD_UNCHANGED can return:
    2D (already single-channel), 3-channel BGR, or 4-channel BGRA (alpha
    is dropped — TBX11K images carry no meaningful alpha information).
    This is an explicit, documented step rather than relying on the source
    file's channels already being identical (R==G==B), so the pipeline's
    channel handling is correct even if that ever changes.
    """
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[2] == 3:
        return cv2.cvtColor(arr, cv2.COLOR_BGR2GRAY)
    if arr.ndim == 3 and arr.shape[2] == 4:
        return cv2.cvtColor(arr, cv2.COLOR_BGRA2GRAY)
    raise ValueError(f"Unsupported array shape for grayscale conversion: {arr.shape}")


def resize_image(gray: np.ndarray, target_size: tuple[int, int], interpolation: str) -> np.ndarray:
    """Resize a single-channel image to `target_size` (width, height).

    TBX11K images are square (512x512), so a direct resize already
    preserves aspect ratio for every image in this dataset. For robustness
    against any non-square input (not expected, but not assumed away
    either), the image is first centered on a black square canvas sized to
    its longer side before resizing — this guarantees the aspect ratio of
    the ORIGINAL content is preserved (no stretching) and nothing is
    cropped, at the cost of adding neutral (zero-value) padding for
    non-square inputs only.
    """
    if interpolation not in _INTERPOLATION_MAP:
        raise ValueError(f"Unknown interpolation method '{interpolation}'. "
                          f"Expected one of {sorted(_INTERPOLATION_MAP)}.")
    cv2_interp = _INTERPOLATION_MAP[interpolation]

    h, w = gray.shape[:2]
    if h != w:
        side = max(h, w)
        canvas = np.zeros((side, side), dtype=gray.dtype)
        y_off, x_off = (side - h) // 2, (side - w) // 2
        canvas[y_off:y_off + h, x_off:x_off + w] = gray
        gray = canvas
        logger.warning("Non-square input (%dx%d) padded to %dx%d before resizing.", w, h, side, side)

    target_w, target_h = target_size
    resized = cv2.resize(gray, (target_w, target_h), interpolation=cv2_interp)
    return resized


def grayscale_to_rgb(gray: np.ndarray) -> np.ndarray:
    """Replicate a single grayscale channel into a 3-channel (H, W, 3) array.

    This is the project's documented channel-handling rule: every image fed
    to the CNN/ViT backbones is 3-channel with R == G == B, built explicitly
    here rather than assumed from the source file's own channel layout.
    """
    if gray.ndim != 2:
        raise ValueError(f"Expected a 2D grayscale array, got shape {gray.shape}")
    return np.stack([gray, gray, gray], axis=-1)


# ------------------------------------------------------------------------------
# Load-time only — never applied to saved files
# ------------------------------------------------------------------------------
def build_normalization_transform(norm_cfg: dict) -> T.Compose:
    """Build a torchvision transform for use when LOADING a processed PNG for
    model training/inference — NOT for preprocessing/saving.

    `norm_cfg` is the `preprocessing.normalization` block from
    configs/config.yaml. method='imagenet' uses standard ImageNet
    mean/std (correct only for backbones pretrained on ImageNet — see
    config comments); method='simple' uses a 0.5/0.5 scaling; method='none'
    returns pixels scaled to [0, 1] with no further normalization.

    Output tensor is float32, shape (3, H, W). Input is expected to be the
    (H, W, 3) uint8 array as saved to the processed PNG (pixel range
    [0, 255]); torchvision's ToTensor() performs the uint8[0,255] ->
    float32[0,1] conversion.
    """
    method = norm_cfg.get("method", "none")
    if method == "imagenet":
        mean, std = norm_cfg["imagenet_mean"], norm_cfg["imagenet_std"]
    elif method == "simple":
        mean, std = norm_cfg["simple_mean"], norm_cfg["simple_std"]
    elif method == "none":
        return T.Compose([T.ToTensor()])
    else:
        raise ValueError(f"Unknown normalization method '{method}'. Expected 'imagenet', 'simple', or 'none'.")

    return T.Compose([T.ToTensor(), T.Normalize(mean=mean, std=std)])


def load_processed_png_as_tensor(path, norm_cfg: dict) -> torch.Tensor:
    """Convenience loader: reads a processed PNG from disk and applies the
    configured load-time normalization transform. For use by FUTURE
    training/evaluation code — not called anywhere in the Prompt-5
    preprocessing pipeline itself (which only ever writes PNGs, never reads
    them back as tensors).
    """
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
        transform = build_normalization_transform(norm_cfg)
        return transform(im)
