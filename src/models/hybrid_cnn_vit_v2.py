"""
Hybrid CNN-ViT V2 (Prompt 22) - addresses the V1 diagnostic finding that
the ViT branch's representation collapses during joint training (see
experiments/hybrid_cnn_vit_v2_design/diagnostic_and_v2_proposal.md).

Reuses CNNBranch and ViTBranch UNCHANGED from the V1 modules
(src/models/cnn_branch.py, src/models/vit_branch.py) - nothing about
either branch's own architecture is modified, per the explicit decision
to keep the CNN branch unchanged and because nothing in the diagnostic
implicated the ViT branch's architecture itself, only its TRAINING
DYNAMICS when co-trained.

Three changes relative to V1's plain concatenation (src/models/hybrid_cnn_vit.py):
  1. LayerNorm on each branch's pooled feature vector before fusion - fixes
     the ~80x raw-scale mismatch documented in the diagnostic (CNN feature
     std ~0.385 vs ViT feature std ~0.0049).
  2. A learnable scalar gate controls how much of the (normalized) ViT
     feature reaches the fusion vector, initialized CNN-dominant (gate
     weight = 0, gate bias = logit(0.12), so every sample starts with
     gate ~= 0.12 regardless of input, and the model starts behaving like
     "CNN-only + a small ViT contribution" rather than treating both
     branches as equally important from step one).
  3. An auxiliary classification head directly on the (normalized) ViT
     CLS feature, used ONLY during training (via `return_extras=True`),
     giving the ViT branch a direct, undiluted gradient signal - the
     diagnostic's strongest evidence was that the SAME ViT branch reaches
     0.87 PR-AUC trained alone but collapses to ~0.12 when starved of
     signal inside the joint model.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from src.models.cnn_branch import CNNBranch
from src.models.vit_branch import ViTBranch


def _init_gate_bias_for_target(target_gate: float) -> float:
    """Inverse-sigmoid: bias value such that sigmoid(bias) == target_gate
    when the gate's input weight is zero (so the gate starts at a FIXED
    value regardless of input, not input-dependent, until training moves
    it away from that starting point)."""
    target_gate = min(max(target_gate, 1e-6), 1 - 1e-6)
    return math.log(target_gate / (1 - target_gate))


class GatedFusion(nn.Module):
    """LayerNorm both branches, compute a learnable per-sample scalar gate
    on the ViT contribution, concatenate CNN-norm with gate*ViT-norm."""

    def __init__(self, cnn_dim: int, vit_dim: int, initial_vit_gate: float = 0.12):
        super().__init__()
        self.cnn_norm = nn.LayerNorm(cnn_dim)
        self.vit_norm = nn.LayerNorm(vit_dim)
        self.gate_linear = nn.Linear(cnn_dim + vit_dim, 1)
        nn.init.zeros_(self.gate_linear.weight)
        nn.init.constant_(self.gate_linear.bias, _init_gate_bias_for_target(initial_vit_gate))
        self.fused_dim = cnn_dim + vit_dim

    def forward(self, cnn_feat: torch.Tensor, vit_feat: torch.Tensor):
        cnn_n = self.cnn_norm(cnn_feat)
        vit_n = self.vit_norm(vit_feat)
        gate = torch.sigmoid(self.gate_linear(torch.cat([cnn_n, vit_n], dim=1))).squeeze(-1)  # (B,)
        gated_vit = vit_n * gate.unsqueeze(-1)
        fused = torch.cat([cnn_n, gated_vit], dim=1)
        return fused, gate, vit_n


class ClassifierHead(nn.Module):
    """Identical shape to V1's head - Linear -> ReLU -> Dropout -> Linear(1)."""

    def __init__(self, in_dim: int, hidden_dim: int = 128, dropout: float = 0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class HybridCNNViTV2(nn.Module):
    """CNN branch + ViT branch -> LayerNorm each -> learnable CNN-dominant
    gate on ViT -> concatenate -> classifier head, with an optional
    auxiliary ViT-only head for training-time supervision only.

    `forward(x)` (default, `return_extras=False`) returns ONLY the main
    logits - this is the inference path and does not compute or require
    the auxiliary head at all. `forward(x, return_extras=True)` also
    returns the auxiliary ViT logits and the gate value, for use by the
    training loop's auxiliary loss and monitoring.
    """

    def __init__(self, img_size: int = 224, in_channels: int = 3,
                 cnn_base_channels: int = 32, vit_embed_dim: int = 192, vit_depth: int = 6,
                 vit_num_heads: int = 3, vit_mlp_ratio: float = 4.0,
                 vit_attn_dropout: float = 0.1, vit_drop_path_rate: float = 0.1,
                 head_hidden_dim: int = 128, head_dropout: float = 0.35,
                 initial_vit_gate: float = 0.12):
        super().__init__()
        self.cnn_branch = CNNBranch(in_channels=in_channels, base_channels=cnn_base_channels)
        self.vit_branch = ViTBranch(img_size=img_size, in_channels=in_channels,
                                     embed_dim=vit_embed_dim, depth=vit_depth,
                                     num_heads=vit_num_heads, mlp_ratio=vit_mlp_ratio,
                                     attn_dropout=vit_attn_dropout, drop_path_rate=vit_drop_path_rate)
        self.fusion = GatedFusion(self.cnn_branch.feature_dim, self.vit_branch.feature_dim,
                                   initial_vit_gate=initial_vit_gate)
        self.head = ClassifierHead(self.fusion.fused_dim, head_hidden_dim, head_dropout)
        self.aux_vit_head = nn.Linear(self.vit_branch.feature_dim, 1)

    def forward(self, x: torch.Tensor, return_extras: bool = False):
        cnn_feat = self.cnn_branch(x)
        vit_feat = self.vit_branch(x)
        fused, gate, vit_norm_feat = self.fusion(cnn_feat, vit_feat)
        main_logits = self.head(fused)

        if not return_extras:
            return main_logits

        aux_logits = self.aux_vit_head(vit_norm_feat).squeeze(-1)
        return main_logits, aux_logits, gate


def count_trainable_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
