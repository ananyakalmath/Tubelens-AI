"""Unit tests for src/explainability/gradcam.py (Phase 6)."""

from __future__ import annotations

import numpy as np
import torch

from src.explainability.gradcam import compute_gradcam, overlay_heatmap_on_image
from src.models.hybrid_cnn_vit_v2 import HybridCNNViTV2


def _tiny_model() -> HybridCNNViTV2:
    # Small-but-valid dims, fast to construct/run for a unit test.
    return HybridCNNViTV2(img_size=64, cnn_base_channels=8, vit_embed_dim=32, vit_depth=2,
                           vit_num_heads=2, head_hidden_dim=16)


def test_gradcam_output_shape_and_range():
    model = _tiny_model()
    image = torch.randn(3, 64, 64)
    result = compute_gradcam(model, image, model.cnn_branch.stage4, input_size=64)
    assert result.heatmap.shape == (64, 64)
    assert np.isfinite(result.heatmap).all()
    assert result.heatmap.min() >= 0.0 - 1e-6
    assert result.heatmap.max() <= 1.0 + 1e-6
    assert 0.0 <= result.predicted_probability <= 1.0


def test_gradcam_does_not_mutate_model_training_mode():
    model = _tiny_model()
    model.eval()
    compute_gradcam(model, torch.randn(3, 64, 64), model.cnn_branch.stage4, input_size=64)
    assert model.training is False

    model.train()
    compute_gradcam(model, torch.randn(3, 64, 64), model.cnn_branch.stage4, input_size=64)
    assert model.training is True


def test_gradcam_responds_to_input_batch_dim():
    model = _tiny_model()
    image = torch.randn(1, 3, 64, 64)  # already batched
    result = compute_gradcam(model, image, model.cnn_branch.stage4, input_size=64)
    assert result.heatmap.shape == (64, 64)


def test_overlay_heatmap_on_image_shape_and_dtype():
    rgb = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
    heatmap = np.random.rand(64, 64).astype(np.float32)
    overlay = overlay_heatmap_on_image(rgb, heatmap)
    assert overlay.shape == (64, 64, 3)
    assert overlay.dtype == np.uint8
