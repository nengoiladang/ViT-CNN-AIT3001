"""ViT nhỏ dành cho ảnh kích thước CIFAR.

Mô hình được xây dựng từ các lớp PyTorch, không dùng trọng số pretrained.
Mặc định, ``forward`` trả về logits của các lớp, cùng giao diện với
``CifarResNet``. Truyền ``return_attention=True`` để nhận thêm trọng số
attention theo từng tầng và từng head để trực quan hóa.
"""
from __future__ import annotations

import math
from typing import Union

import torch
from torch import nn
from torch.nn import functional as F


ImageSize = Union[int, tuple[int, int]]


def _pair(value: ImageSize, name: str) -> tuple[int, int]:
    if isinstance(value, int):
        pair = (value, value)
    elif isinstance(value, tuple) and len(value) == 2:
        pair = value
    else:
        raise ValueError(f"{name} phải là số nguyên hoặc một cặp số nguyên")
    if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in pair):
        raise ValueError(f"Các giá trị của {name} phải là số nguyên dương")
    return pair


class PatchEmbedding(nn.Module):

    def __init__(self, image_size: ImageSize = 32, patch_size: ImageSize = 4,
                 in_channels: int = 3, embed_dim: int = 64):
        super().__init__()
        self.image_size = _pair(image_size, "image_size")
        self.patch_size = _pair(patch_size, "patch_size")
        if any(image % patch for image, patch in zip(self.image_size, self.patch_size)):
            raise ValueError("image_size phải chia hết cho patch_size")
        if in_channels <= 0 or embed_dim <= 0:
            raise ValueError("in_channels và embed_dim phải là số dương")
        self.grid_size = tuple(image // patch for image, patch in zip(self.image_size, self.patch_size))
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.projection = nn.Conv2d(
            in_channels, embed_dim, kernel_size=self.patch_size, stride=self.patch_size
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4:
            raise ValueError("images phải có dạng [batch, channels, height, width]")
        if tuple(images.shape[-2:]) != self.image_size:
            raise ValueError(f"Kích thước ảnh cần là {self.image_size}, nhận được {tuple(images.shape[-2:])}")
        patches = self.projection(images)  
        return patches.flatten(2).transpose(1, 2)  


class _ExplicitMultiHeadAttention(nn.Module):

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        if embed_dim <= 0 or num_heads <= 0 or embed_dim % num_heads:
            raise ValueError("embed_dim phải dương và chia hết cho num_heads")
        if not 0.0 <= dropout < 1.0:
            raise ValueError("dropout phải nằm trong khoảng [0, 1)")

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.attention_dropout = dropout

        self.in_proj_weight = nn.Parameter(torch.empty(3 * embed_dim, embed_dim))
        self.in_proj_bias = nn.Parameter(torch.empty(3 * embed_dim))
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.zeros_(self.in_proj_bias)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        """Tính attention; x có dạng [batch, số_token, embed_dim]."""
        if x.ndim != 3 or x.shape[-1] != self.embed_dim:
            raise ValueError(f"x phải có dạng [batch, số_token, {self.embed_dim}]")

        batch_size, num_tokens, _ = x.shape

        q, k, v = F.linear(x, self.in_proj_weight, self.in_proj_bias).chunk(3, dim=-1)

        q = q.reshape(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.reshape(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.reshape(batch_size, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        weights = torch.softmax(scores, dim=-1)
        dropped_weights = F.dropout(
            weights, p=self.attention_dropout, training=self.training
        )
        attended = torch.matmul(dropped_weights, v)

        attended = attended.transpose(1, 2).contiguous().reshape(
            batch_size, num_tokens, self.embed_dim
        )
        output = self.out_proj(attended)

        if return_attention:
            return output, weights
        return output


class MultiHeadSelfAttention(nn.Module):

    def __init__(self, embed_dim: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.attention = _ExplicitMultiHeadAttention(embed_dim, num_heads, dropout)

    def forward(self, x: torch.Tensor, return_attention: bool = False):
        return self.attention(x, return_attention=return_attention)


class MLP(nn.Module):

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
 
    def __init__(self, image_size: ImageSize = 32, patch_size: ImageSize = 4,
                 in_channels: int = 3, num_classes: int = 10,
                 embed_dim: int = 64, depth: int = 4, num_heads: int = 4,
                 mlp_dim: int | None = None, dropout: float = 0.1,
                 attention_dropout: float = 0.0, use_positional_embedding: bool = True):
        super().__init__()
        if num_classes < 2:
            raise ValueError("num_classes must be at least 2")
        if depth < 1:
            raise ValueError("depth must be at least 1")
        if not 0.0 <= dropout < 1.0 or not 0.0 <= attention_dropout < 1.0:
            raise ValueError("dropout probabilities must be in [0, 1)")
        mlp_dim = 4 * embed_dim if mlp_dim is None else mlp_dim

        self.patch_embed = PatchEmbedding(image_size, patch_size, in_channels, embed_dim)
        num_tokens = self.patch_embed.num_patches + 1  # Các patch token cộng token [CLS]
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
        if not use_positional_embedding:
            # Drop it after initialization so paired runs start with identical shared weights and RNG state.
            self.position_embedding = None

    def _initialize_parameters(self) -> None:
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.position_embedding, std=0.02)
        for module in self.modules():
            if isinstance(module, _ExplicitMultiHeadAttention):
                # Q/K/V dùng cùng cách khởi tạo với các lớp Linear của ViT.
                nn.init.trunc_normal_(module.in_proj_weight, std=0.02)
                nn.init.zeros_(module.in_proj_bias)
            elif isinstance(module, nn.Linear):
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
        if self.position_embedding is not None:
            x = x + self.position_embedding
        x = self.embedding_dropout(x)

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



CifarViT = VisionTransformer


def count_parameters(model: nn.Module, trainable_only: bool = True) -> int:
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )
