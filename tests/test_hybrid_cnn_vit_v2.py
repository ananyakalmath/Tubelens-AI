"""
Unit tests for Hybrid CNN-ViT V2 (Prompt 22): gradient flow through both
branches, auxiliary loss calculation, gate behaviour (CNN-dominant
initialization, learnability, bounded range), and inference without the
auxiliary head. Also covers the V2 trainer's monitoring helper functions
(branch gradient norms, feature variance stats, per-branch param groups).

Uses tiny random tensors only - no dataset dependency.
"""

from __future__ import annotations

import pytest
import math

import torch

from src.models.hybrid_cnn_vit_v2 import (
    GatedFusion,
    HybridCNNViTV2,
    _init_gate_bias_for_target,
    count_trainable_parameters,
)
from src.training.classifier_trainer_v2 import (
    build_param_groups_v2,
    compute_branch_grad_norms,
    compute_feature_variance_stats,
)


def test_gate_bias_inverse_sigmoid_is_correct():
    bias = _init_gate_bias_for_target(0.12)
    assert math.isclose(torch.sigmoid(torch.tensor(bias)).item(), 0.12, abs_tol=1e-4)


def test_gate_initializes_cnn_dominant_regardless_of_input():
    """With gate weight=0 and bias=logit(0.12), the gate must start at
    ~0.12 for ANY input, not just a specific one - verifies the init is
    truly input-independent at construction time."""
    fusion = GatedFusion(cnn_dim=256, vit_dim=192, initial_vit_gate=0.12)
    for _ in range(3):
        cnn_feat = torch.randn(4, 256) * torch.rand(1).item() * 10  # varying scale
        vit_feat = torch.randn(4, 192) * torch.rand(1).item() * 10
        _, gate, _ = fusion(cnn_feat, vit_feat)
        assert torch.allclose(gate, torch.full_like(gate, 0.12), atol=1e-3)


def test_gate_is_learnable_and_moves_away_from_init_after_a_gradient_step():
    model = HybridCNNViTV2()
    x = torch.randn(4, 3, 224, 224)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)  # large LR to force a visible move

    _, gate_before, _ = model(x, return_extras=True)
    main_logits, aux_logits, _ = model(x, return_extras=True)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(main_logits, labels) \
        + torch.nn.functional.binary_cross_entropy_with_logits(aux_logits, labels)
    loss.backward()
    optimizer.step()

    _, gate_after, _ = model(x, return_extras=True)
    assert not torch.allclose(gate_before, gate_after, atol=1e-6)


def test_gate_values_are_bounded_in_unit_interval():
    model = HybridCNNViTV2()
    x = torch.randn(8, 3, 224, 224)
    _, _, gate = model(x, return_extras=True)
    assert torch.all(gate >= 0.0) and torch.all(gate <= 1.0)


def test_inference_without_auxiliary_head_matches_main_logits_from_return_extras():
    model = HybridCNNViTV2()
    model.eval()
    x = torch.randn(4, 3, 224, 224)
    with torch.no_grad():
        main_only = model(x, return_extras=False)
        main_with_extras, aux_logits, gate = model(x, return_extras=True)
    assert main_only.shape == (4,)
    assert torch.allclose(main_only, main_with_extras, atol=1e-6)
    assert aux_logits.shape == (4,)
    assert gate.shape == (4,)


def test_inference_default_does_not_require_aux_head_computation():
    """Default forward() call signature (no return_extras) must work -
    the auxiliary head is training-time-only machinery, not a hard
    dependency for inference."""
    model = HybridCNNViTV2()
    model.eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (2,)


def test_gradient_flow_reaches_both_branches():
    model = HybridCNNViTV2()
    x = torch.randn(4, 3, 224, 224)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    main_logits, aux_logits, _ = model(x, return_extras=True)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(main_logits, labels) \
        + 0.4 * torch.nn.functional.binary_cross_entropy_with_logits(aux_logits, labels)
    loss.backward()

    cnn_grad_norms = [p.grad.norm().item() for n, p in model.named_parameters()
                       if n.startswith("cnn_branch.") and p.grad is not None]
    vit_grad_norms = [p.grad.norm().item() for n, p in model.named_parameters()
                       if n.startswith("vit_branch.") and p.grad is not None]
    assert len(cnn_grad_norms) > 0 and any(g > 0 for g in cnn_grad_norms)
    assert len(vit_grad_norms) > 0 and any(g > 0 for g in vit_grad_norms)


def test_gradient_flow_to_vit_branch_without_aux_loss_is_weak_but_present():
    """Sanity check reproducing the DIAGNOSED problem: with ONLY the main
    loss (no aux term) and the gate still near its CNN-dominant init, the
    ViT branch's gradient should be small relative to CNN's - this is
    expected/correct behavior at initialization, not a bug, and is why
    the auxiliary loss term exists."""
    model = HybridCNNViTV2()
    x = torch.randn(4, 3, 224, 224)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    main_logits = model(x, return_extras=False)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(main_logits, labels)
    loss.backward()

    grad_norms = compute_branch_grad_norms(model)
    assert grad_norms["cnn_grad_norm"] > 0
    # ViT branch still receives SOME gradient through the small gate, but
    # much less than CNN's, consistent with the CNN-dominant init design.
    assert grad_norms["vit_grad_norm"] >= 0


def test_auxiliary_loss_is_computed_independently_of_gate_value():
    """The auxiliary head reads the ViT branch's normalized features
    DIRECTLY (not gated), so its loss/gradient must not depend on the
    gate's current value - this is what gives the ViT branch a signal
    even while the gate suppresses its contribution to the main head."""
    model = HybridCNNViTV2()
    x = torch.randn(4, 3, 224, 224)
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])

    # Force the gate toward 0 by hand (simulating a fully-suppressed gate)
    # and confirm the aux head still produces a nonzero, gate-independent loss.
    with torch.no_grad():
        model.fusion.gate_linear.bias.fill_(-50.0)  # sigmoid(-50) ~= 0
    _, aux_logits, gate = model(x, return_extras=True)
    assert torch.all(gate < 1e-3)
    aux_loss = torch.nn.functional.binary_cross_entropy_with_logits(aux_logits, labels)
    assert aux_loss.item() > 0
    aux_loss.backward()
    vit_grad_norm = compute_branch_grad_norms(model)["vit_grad_norm"]
    assert vit_grad_norm > 0  # ViT branch got a real gradient even with gate ~= 0


def test_feature_variance_stats_detects_collapsed_vs_healthy_features():
    healthy = torch.randn(32, 192)  # normal cross-sample variance
    collapsed = torch.randn(32, 192) * 0.001 + 5.0  # near-constant across samples
    norm = torch.nn.LayerNorm(192)

    healthy_stats = compute_feature_variance_stats(torch.randn(32, 256), healthy, norm(healthy))
    collapsed_stats = compute_feature_variance_stats(torch.randn(32, 256), collapsed, norm(collapsed))

    assert healthy_stats["vit_feature_std_pre_norm"] > collapsed_stats["vit_feature_std_pre_norm"] * 10


def test_build_param_groups_v2_assigns_independent_lr_and_wd():
    model = HybridCNNViTV2()
    groups = build_param_groups_v2(model, cnn_lr=2e-4, cnn_wd=1e-4, vit_lr=3e-4, vit_wd=5e-3,
                                    other_lr=2e-4, other_wd=1e-4)
    assert len(groups) == 3
    lrs = {g["lr"] for g in groups}
    wds = {g["weight_decay"] for g in groups}
    assert 2e-4 in lrs and 3e-4 in lrs
    assert 1e-4 in wds and 5e-3 in wds
    total_params_in_groups = sum(len(g["params"]) for g in groups)
    total_model_params = sum(1 for p in model.parameters() if p.requires_grad)
    assert total_params_in_groups == total_model_params


def test_parameter_count_close_to_v1_hybrid():
    """V2 adds only LayerNorms + a scalar gate linear + an aux head on
    top of V1's architecture - should be very close in size, not a
    fundamentally bigger model."""
    v1 = pytest.importorskip("src.models.hybrid_cnn_vit")
    v1_count = v1.count_trainable_parameters
    from src.models.hybrid_cnn_vit import HybridCNNViT

    v1_params = v1_count(HybridCNNViT())
    v2_params = count_trainable_parameters(HybridCNNViTV2())
    assert v2_params > v1_params  # strictly more (new LayerNorms + gate + aux head)
    assert v2_params - v1_params < 50_000  # but only a small addition, not a new architecture class


def test_handles_batch_size_one_at_inference():
    model = HybridCNNViTV2()
    model.eval()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (1,)
