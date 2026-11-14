"""A small Vision Transformer implemented for CIFAR-sized images.

The model is built from standard PyTorch layers (no pretrained weights). By
default ``forward`` returns class logits, matching ``CifarResNet``. Pass
``return_attention=True`` to additionally receive per-layer, per-head attention
weights for visualization.
"""
from __future__ import annotations

from typing import Union

import torch
from torch import nn


ImageSize = Union[int, tuple[int, int]]


def _pair(value: ImageSize, name: str) -> tuple[int, int]:
    if isinstance(value, int):
        pair = (value, value)
    elif isinstance(value, tuple) and len(value) == 2:
        pair = value
    else:
        raise ValueError(f"{name} must be an int or a pair of ints")
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in pair):
        raise ValueError(f"{name} values must be positive integers")
    return pair


class PatchEmbedding(nn.Module):
    """Split an image into non-overlapping patches and project each patch.

    A convolution whose kernel and stride equal ``patch_size`` performs the
    patch projection directly. Output shape is ``[batch, num_patches, dim]``.
    """

    def __init__(self, image_size: ImageSize = 32, patch_size: ImageSize = 4,
                 in_channels: int = 3, embed_dim: int = 64):
        super().__init__()
        self.image_size = _pair(image_size, "image_size")
        self.patch_size = _pair(patch_size, "patch_size")
        if any(image % patch for image, patch in zip(self.image_size, self.patch_size)):
            raise ValueError("image_size must be divisible by patch_size")
        if in_channels <= 0 or embed_dim <= 0:
            raise ValueError("in_channels and embed_dim must be positive")
        self.grid_size = tuple(image // patch for image, patch in zip(self.image_size, self.patch_size))
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.projection = nn.Conv2d(
            in_channels, embed_dim, kernel_size=self.patch_size, stride=self.patch_size
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError("images must have shape [batch, channels, height, width]")
        if tuple(images.shape[-2:]) != self.image_size:
            raise ValueError(f"expected image size {self.image_size}, got {tuple(images.shape[-2:])}")
        patches = self.projection(images)                 # [B, D, H/P, W/P]
        return patches.flatten(2).transpose(1, 2)        # [B, N, D]


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention with an optional per-head attention matrix."""

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if embed_dim <= 0 or num_heads <= 0 or embed_dim % num_heads:
            raise ValueError("embed_dim must be positive and divisible by num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        self.attention = nn.MultiheadAttention(
            embed_dim, num_heads, dropout=dropout, batch_first=True
        )

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        output, weights = self.attention(
            x, x, x,
            need_weights=return_attention,
            average_attn_weights=False,
        )
        if return_attention:
            # weights: [batch, heads, query_tokens, key_tokens]
            return output, weights
        return output


class MLP(nn.Module):
    """Position-wise feed-forward network used inside a Transformer block."""

    def __init__(self, embed_dim: int, mlp_dim: int, dropout: float = 0.0):
        super().__init__()
        if embed_dim <= 0 or mlp_dim <= 0:
            raise ValueError("embed_dim and mlp_dim must be positive")
        self.layers = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, embed_dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class TransformerEncoderBlock(nn.Module):
    """Pre-LayerNorm Transformer block with residual connections."""

    def __init__(self, embed_dim: int, num_heads: int, mlp_dim: int,
                 dropout: float = 0.0, attention_dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = MultiHeadSelfAttention(embed_dim, num_heads, attention_dropout)
        self.attn_dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(embed_dim)
        self.mlp = MLP(embed_dim, mlp_dim, dropout)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        if return_attention:
            attended, weights = self.attn(self.norm1(x), return_attention=True)
        else:
            attended = self.attn(self.norm1(x), return_attention=False)
        x = x + self.attn_dropout(attended)
        x = x + self.mlp(self.norm2(x))
        if return_attention:
            return x, weights
        return x


class VisionTransformer(nn.Module):
    """Small ViT classifier, default-configured for CIFAR-10 (32x32 RGB).

    Args:
        image_size: Input image height and width (or a pair).
        patch_size: Non-overlapping patch height and width (or a pair).
        in_channels: Number of image channels.
        num_classes: Number of output classes.
        embed_dim: Token embedding dimension. The default (64) is compact for
            CIFAR-10 and keeps the model near the scale of the project's ResNet-20.
        depth: Number of Transformer encoder blocks.
        num_heads: Number of attention heads per block.
        mlp_dim: Hidden dimension of each block's MLP. Defaults to 4*embed_dim.
        dropout: Dropout probability in the MLP and residual outputs.
        attention_dropout: Dropout probability inside attention.

    ``forward(images)`` returns logits shaped ``[B, num_classes]``. With
    ``forward(images, return_attention=True)``, returns ``(logits, attentions)``;
    ``attentions`` is a list of ``depth`` tensors, each shaped
    ``[B, num_heads, 1 + num_patches, 1 + num_patches]``.
    """

    def __init__(self, image_size: ImageSize = 32, patch_size: ImageSize = 4,
                 in_channels: int = 3, num_classes: int = 10,
                 embed_dim: int = 64, depth: int = 4, num_heads: int = 4,
                 mlp_dim: int | None = None, dropout: float = 0.1,
                 attention_dropout: float = 0.0):
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if not 0.0 <= dropout < 1.0 or not 0.0 <= attention_dropout < 1.0:
            raise ValueError("dropout probabilities must be in [0, 1)")
        mlp_dim = 4 * embed_dim if mlp_dim is None else mlp_dim

        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        num_tokens = self.patch_embed.num_patches + 1  # patch tokens plus [CLS]
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.position_embedding = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        self.embedding_dropout = nn.Dropout(dropout)
        self.blocks = nn.ModuleList([
            TransformerEncoderBlock(embed_dim, num_heads, mlp_dim, dropout, attention_dropout)
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)
        self._initialize_parameters()

    def _initialize_parameters(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(module.weight, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, images: torch.Tensor, return_attention: bool = False):
        x = self.patch_embed(images)
        cls = self.cls_token.expand(images.shape[0], -1, -1)
        x = torch.cat((cls, x), dim=1)
        x = self.embedding_dropout(x + self.position_embedding)

        attentions = [] if return_attention else None
        for block in self.blocks:
            if return_attention:
                x, weights = block(x, return_attention=True)
                attentions.append(weights)
            else:
                x = block(x)

        logits = self.head(self.norm(x)[:, 0])
        if return_attention:
            return logits, attentions
        return logits


# Descriptive alias for code that prefers a CIFAR-specific model name.
CifarViT = VisionTransformer


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    """Return the number of model parameters for architecture comparisons."""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )
