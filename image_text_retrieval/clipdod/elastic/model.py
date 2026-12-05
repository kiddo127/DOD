"""Elastic-width OpenCLIP CLIP supernet.

Patches both towers in place: block attention/MLP/LayerNorm modules and the
vision patch embedding / text token embedding are replaced with prefix-slicing
wrappers that reuse the original parameters.  The vision tower forward and
CLIP.encode_text are rebound to slice the class/positional embeddings and the
final projection matrices.  state_dict keys remain identical to plain CLIP.
"""

from __future__ import annotations

import types

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..model import load_openai_clip
from .configs import SubnetConfig, full_config, width_of
from .ops import (
    ElasticConv2d,
    ElasticEmbedding,
    ElasticLayerNorm,
    ElasticLinear,
    ElasticMultiheadAttention,
    ElasticState,
)


class ElasticSupernet:
    def __init__(self, vision: ElasticState, text: ElasticState):
        self.vision = vision
        self.text = text

    def set(self, cfg: SubnetConfig) -> None:
        self.vision.set(cfg)
        self.text.set(cfg)


def elastic_vision_forward(self, x: torch.Tensor):
    st = self.elastic_state
    if self.input_patchnorm:
        raise NotImplementedError("input_patchnorm vision towers are not supported")
    if self.attn_pool is not None:
        raise NotImplementedError("attentional pooling is not supported")
    if self.global_average_pool:
        raise NotImplementedError("global average pooling is not supported")
    if self.output_tokens:
        raise NotImplementedError("output_tokens=True is not supported")

    c = st.hidden_width()
    x = self.conv1(x)
    x = x.reshape(x.shape[0], x.shape[1], -1).permute(0, 2, 1)
    class_embedding = self.class_embedding[:c].to(x.dtype)
    x = torch.cat(
        [class_embedding + torch.zeros(x.shape[0], 1, c, dtype=x.dtype, device=x.device), x],
        dim=1,
    )
    x = x + self.positional_embedding[:, :c].to(x.dtype)
    x = self.patch_dropout(x)
    x = self.ln_pre(x)

    x = x.permute(1, 0, 2)
    x = self.transformer(x)
    x = x.permute(1, 0, 2)

    pooled = x[:, 0]
    pooled = self.ln_post(pooled)
    if self.proj is not None:
        d = st.out_width()
        pooled = pooled @ (self.proj[:c] if d is None else self.proj[:c, :d])
    return pooled


def elastic_encode_text(self, text: torch.Tensor, normalize: bool = False):
    st = self.text_elastic_state
    cast_dtype = self.transformer.get_cast_dtype()
    c = st.hidden_width()

    x = self.token_embedding(text).to(cast_dtype)
    if getattr(self, "cls_emb", None) is not None:
        raise NotImplementedError("cls_emb text towers are not supported")
    seq_len = x.shape[1]
    x = x + self.positional_embedding[:seq_len, :c].to(cast_dtype)
    x = x.permute(1, 0, 2)
    x = self.transformer(x, attn_mask=self.attn_mask)
    x = x.permute(1, 0, 2)

    x = self.ln_final(x)
    pooled = x[torch.arange(x.shape[0], device=x.device), text.argmax(dim=-1)]
    if self.text_projection is not None:
        d = st.out_width()
        pooled = pooled @ (self.text_projection[:c] if d is None
                           else self.text_projection[:c, :d])
    return F.normalize(pooled, dim=-1) if normalize else pooled


def _patch_blocks(blocks, state: ElasticState) -> None:
    for i, block in enumerate(blocks):
        for name in ("ls_1", "ls_2"):
            if not isinstance(getattr(block, name), nn.Identity):
                raise NotImplementedError("LayerScale blocks are not supported")
        block.ln_1 = ElasticLayerNorm(block.ln_1, state)
        block.ln_2 = ElasticLayerNorm(block.ln_2, state)
        block.attn = ElasticMultiheadAttention(block.attn, state, i)
        block.mlp[0] = ElasticLinear(block.mlp[0], state, "ffn_in", i)
        block.mlp[2] = ElasticLinear(block.mlp[2], state, "ffn_out", i)


def patch_elastic_model(model, embed_out_elastic: bool = False):
    vis = model.visual
    vis_transformer = vis.transformer
    vision_state = ElasticState(
        max_hidden=vis_transformer.width,
        num_heads=vis_transformer.resblocks[0].attn.num_heads,
        ffn_hidden=vis_transformer.resblocks[0].mlp[0].out_features,
        num_layers=len(vis_transformer.resblocks),
        out_max=vis.proj.shape[1],
        embed_out_elastic=embed_out_elastic,
    )

    text_state = ElasticState(
        max_hidden=model.transformer.width,
        num_heads=model.transformer.resblocks[0].attn.num_heads,
        ffn_hidden=model.transformer.resblocks[0].mlp[0].out_features,
        num_layers=len(model.transformer.resblocks),
        out_max=model.text_projection.shape[1],
        embed_out_elastic=embed_out_elastic,
    )

    _patch_blocks(vis_transformer.resblocks, vision_state)
    vis.conv1 = ElasticConv2d(vis.conv1, vision_state)
    vis.ln_pre = ElasticLayerNorm(vis.ln_pre, vision_state)
    vis.ln_post = ElasticLayerNorm(vis.ln_post, vision_state)
    vis.elastic_state = vision_state
    vis.forward = types.MethodType(elastic_vision_forward, vis)

    _patch_blocks(model.transformer.resblocks, text_state)
    model.token_embedding = ElasticEmbedding(model.token_embedding, text_state)
    model.ln_final = ElasticLayerNorm(model.ln_final, text_state)
    model.text_elastic_state = text_state
    model.encode_text = types.MethodType(elastic_encode_text, model)

    model.elastic = ElasticSupernet(vision_state, text_state)
    return model


def build_elastic_model(weights_path: str, device="cuda", embed_out_elastic: bool = False):
    model = load_openai_clip(weights_path, device="cpu")
    patch_elastic_model(model, embed_out_elastic=embed_out_elastic)
    return model.to(device)


def set_config(model, cfg: SubnetConfig) -> None:
    model.elastic.set(cfg)


def full_width(model) -> None:
    set_config(model, full_config())


def _linear_params(c: int, h: int, in_f: int, out_f: int, role: str, bias: bool) -> int:
    if role == "ffn_in":
        return h * c + (h if bias else 0)
    if role == "ffn_out":
        return c * h + (c if bias else 0)
    raise ValueError(role)


def active_params(model, cfg: SubnetConfig) -> dict:
    vis = model.elastic.vision
    txt = model.elastic.text

    def tower(st: ElasticState, is_vision: bool, proj_out: int) -> int:
        c = width_of(st.max_hidden, cfg.embed_mult, cfg.round_mode)
        total = 0
        if is_vision:
            k = model.visual.conv1.kernel_size
            in_ch = model.visual.conv1.in_channels // model.visual.conv1.groups
            total += c * in_ch * k[0] * k[1]
            total += c  # class embedding
            total += model.visual.positional_embedding.shape[0] * c
            total += 2 * c  # ln_pre
        else:
            total += model.token_embedding.num_embeddings * c
            total += model.positional_embedding.shape[0] * c
        H, hd0 = st.num_heads, st.head_dim_full
        for i in range(st.num_layers):
            hd = st.head_dim(i)
            h = st.ffn_width(i)
            total += 4 * c                          # ln_1 + ln_2
            total += 3 * (H * hd * c + H * hd)      # packed qkv + bias
            total += c * H * hd + c                 # out_proj + bias
            total += h * c + h                      # ffn_in + bias
            total += c * h + c                      # ffn_out + bias
        total += 2 * c                              # ln_post / final LN
        d = st.out_width(cfg)
        total += c * (proj_out if d is None else d)  # proj / text_projection
        return int(total)

    v = tower(vis, True, model.visual.proj.shape[1])
    t = tower(txt, False, model.text_projection.shape[1])
    return {"vision": v, "text": t, "total": v + t + 1}  # + logit_scale
