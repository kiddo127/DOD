# Copyright (c) 2015-present, Facebook, Inc.
# All rights reserved.
"""Dimension-Ordered Dropout (DOD) Vision Transformer.

DOD keeps the residual-stream width and the number of attention heads fixed,
and applies a *contiguous truncation* inside every attention head and every MLP
hidden layer. For a head of full width ``d_h`` and a configured core ratio
``r = k / d_h``, each training step samples an integer width
``d_h' ~ Uniform{k, k+1, ..., d_h}`` and keeps only the first ``d_h'``
dimensions (an ordered prefix). The same retention ratio is applied to the MLP
hidden width. The attention scale is the full ``head_dim ** -0.5`` and is not
recomputed when the width shrinks.

Because every forward only reads a prefix of the projection matrices, autograd
still produces gradients for the full parameter tensors: one supernet is trained
and the nested prefix subnetworks are extracted at inference without
fine-tuning.
"""

import logging
import math
from collections import OrderedDict
from functools import partial

import torch
import torch.nn as nn
from torch.nn import functional as F

from timm.models.layers import DropPath, PatchEmbed, trunc_normal_
from timm.models.registry import register_model
from timm.models.vision_transformer import _cfg

_logger = logging.getLogger(__name__)

__all__ = [
    'vit_tiny_dod', 'vit_small_dod', 'vit_base_dod',
]


def _init_vit_weights(module: nn.Module, name: str = '', head_bias: float = 0.):
    if isinstance(module, nn.Linear):
        if name.startswith('head'):
            nn.init.zeros_(module.weight)
            nn.init.constant_(module.bias, head_bias)
        else:
            trunc_normal_(module.weight, std=.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
        nn.init.zeros_(module.bias)
        nn.init.ones_(module.weight)


class Mlp(nn.Module):
    """MLP whose hidden width is an ordered prefix (or a gathered index set)."""

    def __init__(self, in_features, hidden_features=None, out_features=None,
                 act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

        self.mlp_mask_point = hidden_features
        self.mlp_index = None

    def forward(self, x):
        if self.training:
            if self.mlp_index is not None:
                fc1_weight = self.fc1.weight[self.mlp_index, :]
                fc1_bias = self.fc1.bias[self.mlp_index]
            else:
                fc1_weight = self.fc1.weight[:self.mlp_mask_point, :]
                fc1_bias = self.fc1.bias[:self.mlp_mask_point]
            x = F.linear(x, fc1_weight, fc1_bias)
        else:
            x = self.fc1(x)

        x = self.act(x)
        x = self.drop(x)

        if self.training:
            if self.mlp_index is not None:
                fc2_weight = self.fc2.weight[:, self.mlp_index]
            else:
                fc2_weight = self.fc2.weight[:, :self.mlp_mask_point]
            x = F.linear(x, fc2_weight, self.fc2.bias)
        else:
            x = self.fc2(x)
        x = self.drop(x)
        return x


class Attention(nn.Module):
    """Multi-head attention with an elastic per-head dimension."""

    def __init__(self, dim, num_heads=8, qkv_bias=False, attn_drop=0., proj_drop=0.):
        super().__init__()
        self.num_heads = num_heads
        head_dim = dim // num_heads
        # DOD keeps the full-head-dim scale even when the active width shrinks.
        self.scale = head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

        self.head_mask_point = head_dim
        self.head_index = None

    def forward(self, x):
        B, N, C = x.shape
        H = self.num_heads
        hd0 = C // H
        if self.training:
            if self.head_index is not None:
                idx = self.head_index
                h = idx.numel()
                qkv_weight = self.qkv.weight.reshape(3, H, hd0, C)[:, :, idx, :].reshape(3 * H * h, C)
                qkv_bias = self.qkv.bias.reshape(3, H, hd0)[:, :, idx].reshape(3 * H * h)
            else:
                h = self.head_mask_point
                qkv_weight = self.qkv.weight.reshape(3, H, hd0, C)[:, :, :h, :].reshape(3 * H * h, C)
                qkv_bias = self.qkv.bias.reshape(3, H, hd0)[:, :, :h].reshape(3 * H * h)
            qkv = F.linear(x, qkv_weight, qkv_bias).reshape(B, N, 3, H, h).permute(2, 0, 3, 1, 4)
        else:
            qkv = self.qkv(x).reshape(B, N, 3, H, hd0).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        x = F.scaled_dot_product_attention(
            q, k, v, scale=self.scale,
            dropout_p=self.attn_drop.p if self.training else 0.0)
        x = x.transpose(1, 2).reshape(B, N, -1)

        if self.training:
            if self.head_index is not None:
                proj_weight = self.proj.weight.reshape(C, H, hd0)[:, :, self.head_index].reshape(C, H * h)
            else:
                proj_weight = self.proj.weight.reshape(C, H, hd0)[:, :, :h].reshape(C, H * h)
            x = F.linear(x, proj_weight, self.proj.bias)
        else:
            x = self.proj(x)
        x = self.proj_drop(x)
        return x


class Block(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4., qkv_bias=False, drop=0.,
                 attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = Attention(dim, num_heads=num_heads, qkv_bias=qkv_bias,
                              attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio),
                       act_layer=act_layer, drop=drop)

    def forward(self, x):
        x = x + self.drop_path(self.attn(self.norm1(x)))
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x


class VisionTransformerDOD(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4., qkv_bias=True,
                 drop_rate=0., attn_drop_rate=0., drop_path_rate=0.,
                 embed_layer=PatchEmbed, norm_layer=None, act_layer=None,
                 weight_init='', kernel_ratio=0.25):
        super().__init__()
        self.kernel_ratio = kernel_ratio   # core ratio r = k / head_dim
        self.num_heads = num_heads
        self.num_classes = num_classes
        self.num_features = self.embed_dim = embed_dim

        norm_layer = norm_layer or partial(nn.LayerNorm, eps=1e-6)
        act_layer = act_layer or nn.GELU

        self.patch_embed = embed_layer(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans,
            embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.Sequential(*[
            Block(dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                  qkv_bias=qkv_bias, drop=drop_rate, attn_drop=attn_drop_rate,
                  drop_path=dpr[i], norm_layer=norm_layer, act_layer=act_layer)
            for i in range(depth)])
        self.norm = norm_layer(embed_dim)
        self.pre_logits = nn.Identity()
        self.head = nn.Linear(self.num_features, num_classes) if num_classes > 0 else nn.Identity()

        self.init_weights(weight_init)

    def init_weights(self, mode=''):
        assert mode in ('jax', 'jax_nlhb', 'nlhb', '')
        head_bias = -math.log(self.num_classes) if 'nlhb' in mode else 0.
        trunc_normal_(self.pos_embed, std=.02)
        trunc_normal_(self.cls_token, std=.02)
        self.apply(partial(_init_vit_weights, head_bias=head_bias))

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'pos_embed', 'cls_token'}

    def get_classifier(self):
        return self.head

    def generate_mask(self, progress=1.0):
        """Sample one ordered-prefix width for this forward pass."""
        with torch.no_grad():
            device = self.pos_embed.device
            head_dim = self.embed_dim // self.num_heads
            # k core dimensions are always kept; the truncation point is
            # uniform over {k, k+1, ..., head_dim}.
            prefix_len = max(1, int(round(head_dim * self.kernel_ratio * progress)))
            leaf_len = head_dim - prefix_len
            if leaf_len > 0:
                sampled_idx = torch.multinomial(
                    torch.ones(leaf_len + 1, device=device), num_samples=1).item()
            else:
                sampled_idx = 0
            head_mask_point = prefix_len + sampled_idx

            for blk in self.blocks:
                blk.attn.head_mask_point = head_mask_point
                blk.attn.head_index = None
                blk.mlp.mlp_mask_point = head_mask_point * self.num_heads * 4
                blk.mlp.mlp_index = None

    def forward_features(self, x):
        x = self.patch_embed(x)
        cls_token = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = self.pos_drop(x + self.pos_embed)
        x = self.blocks(x)
        x = self.norm(x)
        return self.pre_logits(x[:, 0])

    def forward(self, x, progress=1.0):
        if self.training:
            self.generate_mask(progress=progress)
        x = self.forward_features(x)
        return self.head(x)


@register_model
def vit_tiny_dod(pretrained=True, **kwargs):
    model = VisionTransformerDOD(
        patch_size=16, embed_dim=192, depth=12, num_heads=3, mlp_ratio=4,
        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    model.default_cfg = _cfg()
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            url="https://dl.fbaipublicfiles.com/deit/deit_tiny_patch16_224-a1311bcf.pth",
            map_location="cpu", check_hash=True)
        model.load_state_dict(checkpoint["model"])
    return model


@register_model
def vit_small_dod(pretrained=True, **kwargs):
    model = VisionTransformerDOD(
        patch_size=16, embed_dim=384, depth=12, num_heads=6, mlp_ratio=4,
        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    model.default_cfg = _cfg()
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            url="https://dl.fbaipublicfiles.com/deit/deit_small_patch16_224-cd65a155.pth",
            map_location="cpu", check_hash=True)
        model.load_state_dict(checkpoint["model"])
    return model


@register_model
def vit_base_dod(pretrained=True, **kwargs):
    model = VisionTransformerDOD(
        patch_size=16, embed_dim=768, depth=12, num_heads=12, mlp_ratio=4,
        qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6), **kwargs)
    model.default_cfg = _cfg()
    if pretrained:
        checkpoint = torch.hub.load_state_dict_from_url(
            url="https://dl.fbaipublicfiles.com/deit/deit_base_patch16_224-b5f2ef4d.pth",
            map_location="cpu", check_hash=True)
        model.load_state_dict(checkpoint["model"])
    return model


def create_model(model, pretrained, num_classes, kernel_ratio=0.25):
    kw = dict(num_classes=num_classes, kernel_ratio=kernel_ratio)
    if 'vit_base' in model:
        return vit_base_dod(pretrained=pretrained, **kw)
    if 'vit_small' in model:
        return vit_small_dod(pretrained=pretrained, **kw)
    if 'vit_tiny' in model:
        return vit_tiny_dod(pretrained=pretrained, **kw)
    raise ValueError(model)
