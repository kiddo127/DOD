"""Elastic DeiT/ViT supernet that holds the maximum-width weights.

The supernet keeps full-width parameters; each subnetwork forward reads a prefix
of them. Parameter names match a plain DeiT so a DeiT checkpoint can be loaded
into the supernet and vice versa.
"""

import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.models.layers import trunc_normal_


def _init_vit_weights(module: nn.Module, name: str = ''):
    if isinstance(module, nn.Linear):
        if name.startswith('head'):
            nn.init.zeros_(module.weight)
            nn.init.constant_(module.bias, 0.)
        else:
            trunc_normal_(module.weight, std=.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.BatchNorm2d)):
        nn.init.zeros_(module.bias)
        nn.init.ones_(module.weight)

from .ops import (
    ElasticAttention,
    ElasticBlock,
    ElasticLayerNorm,
    ElasticMlp,
    ElasticPatchEmbed,
    width_of,
)
from .subnets import SubnetConfig, full_config

_logger = logging.getLogger(__name__)

__all__ = ["ElasticVisionTransformer", "build_elastic_model", "MODEL_CONFIGS"]


MODEL_CONFIGS = {
    "vit_tiny": dict(embed_dim=192, depth=12, num_heads=3, mlp_ratio=4, patch_size=16, img_size=224),
    "vit_small": dict(embed_dim=384, depth=12, num_heads=6, mlp_ratio=4, patch_size=16, img_size=224),
    "vit_base": dict(embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, patch_size=16, img_size=224),
    "deit_tiny_patch16_224": dict(embed_dim=192, depth=12, num_heads=3, mlp_ratio=4, patch_size=16, img_size=224),
    "deit_small_patch16_224": dict(embed_dim=384, depth=12, num_heads=6, mlp_ratio=4, patch_size=16, img_size=224),
    "deit_base_patch16_224": dict(embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, patch_size=16, img_size=224),
    "deit_base_patch16_384": dict(embed_dim=768, depth=12, num_heads=12, mlp_ratio=4, patch_size=16, img_size=384),
}


class ElasticVisionTransformer(nn.Module):
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=1000,
                 embed_dim=768, depth=12, num_heads=12, mlp_ratio=4.0, qkv_bias=True,
                 drop_rate=0.0, attn_drop_rate=0.0, drop_path_rate=0.0,
                 act_layer=nn.GELU, weight_init=""):
        super().__init__()
        self.num_classes = num_classes
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.in_chans = in_chans
        self.num_heads = num_heads
        self.mlp_hidden = int(embed_dim * mlp_ratio)
        self.num_tokens = 1

        self.patch_embed = ElasticPatchEmbed(
            img_size=img_size, patch_size=patch_size, in_chans=in_chans, embed_dim=embed_dim)
        num_patches = self.patch_embed.num_patches

        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))
        self.pos_drop = nn.Dropout(p=drop_rate)

        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, depth)]
        self.blocks = nn.Sequential(*[
            ElasticBlock(
                dim=embed_dim, num_heads=num_heads, mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                drop=drop_rate, attn_drop=attn_drop_rate, drop_path=dpr[i], act_layer=act_layer)
            for i in range(depth)])
        self.norm = ElasticLayerNorm(embed_dim)
        self.pre_logits = nn.Identity()
        self.head = nn.Linear(embed_dim, num_classes) if num_classes > 0 else nn.Identity()

        # active subnet state
        self.embed_mult = 1.0
        self.round_mode = "floor"

        self.init_weights(weight_init)

    # ------------------------------------------------------------------ init
    def init_weights(self, mode=""):
        assert mode in ("jax", "jax_nlhb", "nlhb", "")
        trunc_normal_(self.pos_embed, std=0.02)
        trunc_normal_(self.cls_token, std=0.02)
        self.apply(_init_vit_weights)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {"pos_embed", "cls_token"}

    def get_classifier(self):
        return self.head

    # --------------------------------------------------------------- subnet
    def set_subnet(self, cfg: SubnetConfig):
        self.embed_mult = cfg.embed_mult
        self.round_mode = cfg.round_mode
        for m in self.modules():
            if isinstance(m, (ElasticPatchEmbed, ElasticMlp, ElasticAttention, ElasticLayerNorm)):
                m.embed_mult = cfg.embed_mult
                m.mlp_mult = cfg.mlp_mult
                m.head_mult = cfg.head_mult
                m.round_mode = cfg.round_mode
        if getattr(cfg, "layer_mults", None) is not None:
            assert len(cfg.layer_mults) == len(self.blocks), "layer_mults length != depth"
            for blk, mult in zip(self.blocks, cfg.layer_mults):
                blk.mlp.mlp_mult = mult
                blk.attn.head_mult = mult
        return self

    def active_embed_dim(self, cfg=None):
        mult = self.embed_mult if cfg is None else cfg.embed_mult
        mode = self.round_mode if cfg is None else cfg.round_mode
        return width_of(self.embed_dim, mult, mode)

    @torch.no_grad()
    def active_params(self, cfg: SubnetConfig = None) -> int:
        if cfg is None:
            cfg = full_config()
        c = width_of(self.embed_dim, cfg.embed_mult, cfg.round_mode)
        H = self.num_heads
        P = self.patch_size * self.patch_size * self.in_chans
        total = c * P + c                      # patch embed
        total += c * (self.patch_embed.num_patches + 1)  # cls + pos
        layer_mults = getattr(cfg, "layer_mults", None)
        for i in range(len(self.blocks)):
            mult = layer_mults[i] if layer_mults is not None else None
            h_mult = cfg.mlp_mult if mult is None else mult
            hd_mult = cfg.head_mult if mult is None else mult
            hd = width_of(self.embed_dim // H, hd_mult, cfg.round_mode)
            h = width_of(self.mlp_hidden, h_mult, cfg.round_mode)
            total += 2 * 2 * c                    # two LayerNorms
            total += 3 * H * hd * c + 3 * H * hd  # qkv
            total += c * H * hd + c               # proj
            total += h * c + h                    # fc1
            total += c * h + c                    # fc2
        total += 2 * c                           # final LN
        if isinstance(self.head, nn.Linear):
            total += self.num_classes * c + self.num_classes
        return int(total)

    # -------------------------------------------------------------- forward
    def forward_features(self, x):
        x = self.patch_embed(x)
        c = x.shape[-1]
        cls_token = self.cls_token[:, :, :c].expand(x.shape[0], -1, -1)
        x = torch.cat((cls_token, x), dim=1)
        x = self.pos_drop(x + self.pos_embed[:, :, :c])
        x = self.blocks(x)
        x = self.norm(x)
        return self.pre_logits(x[:, 0])

    def forward(self, x):
        x = self.forward_features(x)
        if isinstance(self.head, nn.Linear):
            x = F.linear(x, self.head.weight[:, : x.shape[-1]], self.head.bias)
        else:
            x = self.head(x)
        return x


_ALIASES = {
    "deit_tiny_distilled_patch16_224": "deit_tiny_patch16_224",
    "deit_small_distilled_patch16_224": "deit_small_patch16_224",
    "deit_base_distilled_patch16_224": "deit_base_patch16_224",
}


def build_elastic_model(name="deit_tiny_patch16_224", num_classes=1000, **kwargs):
    if name in _ALIASES:
        _logger.warning("%s has no distilled head; building the non-distilled elastic equivalent", name)
        name = _ALIASES[name]
    if name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown elastic model: {name}")
    cfg = dict(MODEL_CONFIGS[name])
    cfg.update(kwargs)
    return ElasticVisionTransformer(num_classes=num_classes, **cfg)
