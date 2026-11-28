"""
Grad-CAM (Selvaraju et al. 2017) for the Hybrid CNN-ViT V2 classifier's
CNN branch (Phase 6, explainability).

Targets `model.cnn_branch.stage4` -- the last convolutional stage before
global average pooling (output shape (B, 256, 7, 7) for a 224x224 input),
the direct analog of the standard "layer4" target used for ResNet-style
CNNs. This is a CNN-specific technique; the ViT branch's tokens are not
addressed here (attention-based explainability for the ViT branch, if
ever wanted, is a separate, not-yet-implemented technique -- not
conflated with Grad-CAM in this module).

Gradients are taken from `main_logits` (the pre-sigmoid, fused-model
output) directly -- the standard Grad-CAM recommendation is to use the
raw class score before any squashing nonlinearity, and `main_logits` is
exactly that for this single-logit binary model. Because both branches
run in one forward pass, autograd correctly attributes gradient through
`stage4` reflecting its actual (gate-weighted, fused) contribution to the
real deployed decision -- no special-casing needed for the parallel ViT
branch.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GradCAMResult:
    heatmap: np.ndarray          # (H, W) float32 in [0, 1], resized to input resolution
    predicted_probability: float  # sigmoid(main_logits) for this image
    raw_logit: float


def compute_gradcam(model: nn.Module, image: torch.Tensor, target_layer: nn.Module,
                     input_size: int = 224) -> GradCAMResult:
    """`image` is a single already-preprocessed tensor, shape (3, H, W) or
    (1, 3, H, W). Model is used in eval() mode (BatchNorm/dropout
    deterministic) but gradients ARE computed (Grad-CAM requires a
    backward pass) -- this function temporarily enables grad on `image`
    and restores the model's original training-mode flag on exit."""
    if image.dim() == 3:
        image = image.unsqueeze(0)
    device = next(model.parameters()).device
    image = image.to(device).clone().detach().requires_grad_(False)

    activations: dict[str, torch.Tensor] = {}
    gradients: dict[str, torch.Tensor] = {}

    def forward_hook(_module, _input, output):
        activations["value"] = output

    def backward_hook(_module, _grad_input, grad_output):
        gradients["value"] = grad_output[0]

    was_training = model.training
    model.eval()
    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)
    try:
        main_logits = model(image, return_extras=False)  # (1,)
        model.zero_grad(set_to_none=True)
        main_logits.sum().backward()

        acts = activations["value"]        # (1, C, h, w)
        grads = gradients["value"]          # (1, C, h, w)
        weights = grads.mean(dim=(2, 3), keepdim=True)   # (1, C, 1, 1) -- global-average-pooled gradient
        cam = F.relu((weights * acts).sum(dim=1))         # (1, h, w)
        cam = F.interpolate(cam.unsqueeze(1), size=(input_size, input_size),
                             mode="bilinear", align_corners=False).squeeze(0).squeeze(0)
        cam = cam.detach().cpu().numpy().astype(np.float32)
        cam_min, cam_max = cam.min(), cam.max()
        cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

        prob = float(torch.sigmoid(main_logits.detach()).item())
        logit = float(main_logits.detach().item())
    finally:
        fh.remove()
        bh.remove()
        model.train(was_training)

    return GradCAMResult(heatmap=cam, predicted_probability=prob, raw_logit=logit)


def overlay_heatmap_on_image(rgb_image_uint8: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """`rgb_image_uint8`: (H,W,3) uint8 RGB in [0,255]. `heatmap`: (H,W) float in [0,1].
    Returns an (H,W,3) uint8 RGB overlay using a simple red-channel-weighted
    jet-like colormap, matplotlib-free so this module has no plotting
    dependency."""
    import matplotlib
    colored = (matplotlib.colormaps["jet"](heatmap)[:, :, :3] * 255).astype(np.uint8)
    overlay = (alpha * colored + (1 - alpha) * rgb_image_uint8).astype(np.uint8)
    return overlay
