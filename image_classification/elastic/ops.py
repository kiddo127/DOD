"""Elastic (width-switchable) ViT primitives.

All modules keep the *maximum* weights (same shapes/names as the baseline DeiT
model) and slice prefixes of them at forward time according to the attributes
``embed_mult`` / ``mlp_mult`` / ``head_mult`` and the rounding mode
``round_mode``.  Because every forward only uses a prefix of each parameter,
autograd produces dense gradients for the full parameter tensors and a single
supernet can be trained end-to-end.

Rounding modes:
    floor    int(dim * mult)                 (SNN, MatFormer)
    round    round(dim * mult)               (generic)
    ceil     ceil(dim * mult)                (Fjord / Ordered Dropout)
    make_div make_divisible(dim * mult, 8)   (US-Net)
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "width_of",
    "make_divisible",
    "ElasticLayerNorm",
    "ElasticPatchEmbed",
    "ElasticMlp",
    "ElasticAttention",
    "ElasticBlock",
]

_MAKE_DIVISOR = 8


def make_divisible(v, divisor=_MAKE_DIVISOR, min_value=1):
    """Same rule as slimmable_networks/models/slimmable_ops.py:make_divisible."""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    # Make sure that round down does not go down by more than 10%.
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def width_of(max_dim, mult, mode="floor"):
    """Active width for a dimension of size ``max_dim`` scaled by ``mult``."""
    if mult is None:
        return max_dim
    if mult >= 1.0 - 1e-9:
        return max_dim
    v = max_dim * float(mult)
    if mode == "ceil":
        out = math.ceil(v)
    elif mode == "round":
        out = int(round(v))
    elif mode == "make_div":
        out = make_divisible(v)
    elif mode == "floor":
        out = int(v)
    else:
        raise ValueError(f"unknown round_mode: {mode}")
    return max(1, min(max_dim, out))


class ElasticLayerNorm(nn.Module):
    """LayerNorm whose affine parameters are sliced to the active channel count.

    LayerNorm normalises over the channel dimension, so when the residual stream
    is narrowed the normalisation statistics (there are none stored) and the
    gain/bias must simply be truncated to the same prefix.
    """

    def __init__(self, normalized_shape, eps=1e-6):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = tuple(normalized_shape)
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(*self.normalized_shape))
        self.bias = nn.Parameter(torch.zeros(*self.normalized_shape))
        self.embed_mult = 1.0
        self.round_mode = "floor"

    def forward(self, x):
        c = x.shape[-1]
        return F.layer_norm(x, (c,), self.weight[:c], self.bias[:c], self.eps)


class ElasticPatchEmbed(nn.Module):
    """timm-PatchEmbed compatible module with an elastic output channel count."""

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        self.img_size = (img_size, img_size) if isinstance(img_size, int) else tuple(img_size)
        self.patch_size = (patch_size, patch_size) if isinstance(patch_size, int) else tuple(patch_size)
        assert self.img_size[0] % self.patch_size[0] == 0 and self.img_size[1] % self.patch_size[1] == 0
        self.grid_size = (self.img_size[0] // self.patch_size[0], self.img_size[1] // self.patch_size[1])
        self.num_patches = self.grid_size[0] * self.grid_size[1]
        self.proj = nn.Conv2d(
            in_chans, embed_dim, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.embed_mult = 1.0
        self.round_mode = "floor"

    def forward(self, x):
        c = width_of(self.proj.out_channels, self.embed_mult, self.round_mode)
        y = F.conv2d(x, self.proj.weight[:c], self.proj.bias[:c], stride=self.proj.stride)
        return y.flatten(2).transpose(1, 2)


class ElasticMlp(nn.Module):
    """MLP with elastic hidden width (fc1 output / fc2 input prefix)."""

    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.0):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)
        self.hidden_features = hidden_features
        self.mlp_mult = 1.0
        self.round_mode = "floor"

    def forward(self, x):
        c = x.shape[-1]
        h = width_of(self.hidden_features, self.mlp_mult, self.round_mode)
        y = F.linear(x, self.fc1.weight[:h, :c], self.fc1.bias[:h])
        y = self.drop(self.act(y))
        y = F.linear(y, self.fc2.weight[:c, :h], self.fc2.bias[:c])
        return self.drop(y)


class ElasticAttention(nn.Module):
    """Multi-head attention with elastic *per-head* head_dim.

    The fused qkv layout is ``(3, num_heads, head_dim, dim)``.  Narrowing the
    head dim keeps every attention head alive (only a prefix of each head's
    channels is used), matching the "head dim" elasticity requested for these
    methods.  The attention scale must be recomputed from the active head dim.
    """

    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0.0, proj_drop=0.0):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim, "dim must be divisible by num_heads"
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)
        self.head_mult = 1.0
        self.round_mode = "floor"

    def forward(self, x):
        B, N, c = x.shape
        H, hd0 = self.num_heads, self.head_dim
        hd = width_of(hd0, self.head_mult, self.round_mode)

        w = self.qkv.weight.reshape(3, H, hd0, -1)[:, :, :hd, :c].reshape(3 * H * hd, c)
        if self.qkv.bias is not None:
            b = self.qkv.bias.reshape(3, H, hd0)[:, :, :hd].reshape(3 * H * hd)
        else:
            b = None
        qkv = F.linear(x, w, b).reshape(B, N, 3, H, hd).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        scale = hd ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        z = (attn @ v).transpose(1, 2).reshape(B, N, H * hd)
        pw = self.proj.weight.reshape(self.dim, H, hd0)[:c, :, :hd].reshape(c, H * hd)
        pb = self.proj.bias[:c] if self.proj.bias is not None else None
        z = F.linear(z, pw, pb)
        return self.proj_drop(z)


class ElasticBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0, qkv_bias=False, drop=0.0,
                 attn_drop=0.0, drop_path=0.0, act_layer=nn.GELU):
        super().__init__()
        from timm.models.layers import DropPath

        self.norm1 = ElasticLayerNorm(dim)
        self.attn = ElasticAttention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                                     attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.norm2 = ElasticLayerNorm(dim)
        self.mlp = ElasticMlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                              act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x
