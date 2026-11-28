"""
From-scratch ViT-Tiny-style branch for the Hybrid CNN-ViT classifier
(Phase 5, Task 2). No pretrained weights, no timm dependency - plain
torch.nn primitives only, matching the project's U-Net/GAN precedent.

Deliberately sized far below ViT-Base (embed_dim=192, depth=6, heads=3
instead of 768/12/12) because training a full ViT from scratch on ~6,600
images (and only ~450-530 positive) is known to be unreliable without
either large pretraining corpora or a much smaller model. See
experiments/hybrid_cnn_vit_design/architecture_design_report.md for the
full rationale, including the stochastic-depth regularization below.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class PatchEmbed(nn.Module):
    """Non-overlapping patch embedding via a single strided conv
    (mathematically equivalent to splitting into patches and applying a
    shared linear projection, but avoids an explicit unfold/reshape)."""

    def __init__(self, img_size: int = 224, patch_size: int = 16,
                 in_channels: int = 3, embed_dim: int = 192):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size={img_size} must be divisible by patch_size={patch_size}")
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(in_channels, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.proj(x)                      # (B, embed_dim, grid, grid)
        x = x.flatten(2).transpose(1, 2)       # (B, num_patches, embed_dim)
        return x


class DropPath(nn.Module):
    """Stochastic depth: randomly drops the ENTIRE residual branch (not
    individual units, unlike dropout) for a fraction of samples in the
    batch during training. A standard from-scratch-ViT regularizer, no-op
    at eval time and when drop_prob=0."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
        random_tensor.floor_()
        return x.div(keep_prob) * random_tensor


class TransformerBlock(nn.Module):
    """Standard pre-norm transformer encoder block: LN -> MHSA -> residual,
    LN -> MLP -> residual. `nn.MultiheadAttention` (batch_first=True) is
    used directly rather than hand-rolling attention, since it is a plain
    algorithmic primitive shipped with torch, not a pretrained component."""

    def __init__(self, embed_dim: int = 192, num_heads: int = 3, mlp_ratio: float = 4.0,
                 attn_dropout: float = 0.1, drop_path: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=attn_dropout, batch_first=True)
        self.drop_path1 = DropPath(drop_path)

        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(attn_dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.Dropout(attn_dropout),
        )
        self.drop_path2 = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        x = x + self.drop_path1(attn_out)
        x = x + self.drop_path2(self.mlp(self.norm2(x)))
        return x


class ViTBranch(nn.Module):
    """ViT-Tiny-style feature extractor.

    Input:  (B, in_channels, img_size, img_size)
    Output: (B, embed_dim) - the final-layer CLS token.
    """

    def __init__(self, img_size: int = 224, patch_size: int = 16, in_channels: int = 3,
                 embed_dim: int = 192, depth: int = 6, num_heads: int = 3, mlp_ratio: float = 4.0,
                 attn_dropout: float = 0.1, drop_path_rate: float = 0.1):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, in_channels, embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.pos_embed, std=0.02)

        drop_path_rates = [drop_path_rate * i / max(1, depth - 1) for i in range(depth)]
        self.blocks = nn.ModuleList([
            TransformerBlock(embed_dim, num_heads, mlp_ratio, attn_dropout, drop_path_rates[i])
            for i in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.feature_dim = embed_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.patch_embed(x)                                  # (B, num_patches, embed_dim)
        cls = self.cls_token.expand(tokens.shape[0], -1, -1)           # (B, 1, embed_dim)
        tokens = torch.cat([cls, tokens], dim=1)                       # (B, num_patches+1, embed_dim)
        tokens = tokens + self.pos_embed
        for block in self.blocks:
            tokens = block(tokens)
        tokens = self.norm(tokens)
        return tokens[:, 0]                                            # CLS token
