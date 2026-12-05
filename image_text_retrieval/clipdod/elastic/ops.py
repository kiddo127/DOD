"""Elastic-width primitives for OpenCLIP transformers.

All wrappers keep the maximum-width parameters and slice prefixes at forward
time according to a per-tower ``ElasticState``.  Parameter names are preserved
so state_dict keys stay identical to plain OpenCLIP.

Unlike the DOD modules, the five elastic methods use the *active* head dim in
the attention scale (``hd ** -0.5``), matching the reference ports.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .configs import SubnetConfig, full_config, width_of


class ElasticState:
    def __init__(self, max_hidden: int, num_heads: int, ffn_hidden: int, num_layers: int,
                 out_max: int | None = None, embed_out_elastic: bool = False):
        self.max_hidden = int(max_hidden)
        self.num_heads = int(num_heads)
        self.head_dim_full = self.max_hidden // self.num_heads
        self.ffn_hidden = int(ffn_hidden)
        self.num_layers = int(num_layers)
        # out_max = full width of the final shared projection (512 for CLIP);
        # when embed_out_elastic, the projection output columns shrink with
        # embed_mult so both towers emit the same, narrower embedding dim.
        self.out_max = int(out_max) if out_max is not None else None
        self.embed_out_elastic = bool(embed_out_elastic)
        self.cfg: SubnetConfig = full_config()

    def set(self, cfg: SubnetConfig) -> None:
        if cfg.layer_mults is not None and len(cfg.layer_mults) != self.num_layers:
            raise ValueError(
                f"layer_mults length {len(cfg.layer_mults)} != {self.num_layers}"
            )
        self.cfg = cfg

    def _layer_mult(self, layer_idx: int | None, global_mult: float) -> float:
        if self.cfg.layer_mults is not None and layer_idx is not None:
            return self.cfg.layer_mults[layer_idx]
        return global_mult

    def hidden_width(self) -> int:
        return width_of(self.max_hidden, self.cfg.embed_mult, self.cfg.round_mode)

    def head_dim(self, layer_idx: int | None) -> int:
        mult = self._layer_mult(layer_idx, self.cfg.head_mult)
        return width_of(self.head_dim_full, mult, self.cfg.round_mode)

    def ffn_width(self, layer_idx: int | None) -> int:
        mult = self._layer_mult(layer_idx, self.cfg.mlp_mult)
        return width_of(self.ffn_hidden, mult, self.cfg.round_mode)

    def out_width(self, cfg: SubnetConfig | None = None) -> int | None:
        """Final projected-embedding width (shared by both towers).

        Returns None when the output is kept at full width (no column slicing).
        """
        if not self.embed_out_elastic or self.out_max is None:
            return self.out_max
        cfg = cfg if cfg is not None else self.cfg
        return width_of(self.out_max, cfg.embed_mult, cfg.round_mode)


class ElasticLinear(nn.Linear):
    ROLES = ("ffn_in", "ffn_out")

    def __init__(self, src: nn.Linear, state: ElasticState, role: str, layer_idx: int | None = None):
        if role not in self.ROLES:
            raise ValueError(f"unknown role {role}")
        super().__init__(src.in_features, src.out_features, bias=src.bias is not None)
        self.weight = src.weight
        self.bias = src.bias
        self.state = state
        self.role = role
        self.layer_idx = layer_idx

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, role={self.role}, layer={self.layer_idx}"

    def forward(self, x: Tensor) -> Tensor:
        c = self.state.hidden_width()
        h = self.state.ffn_width(self.layer_idx)
        if self.role == "ffn_in":
            if c == self.in_features and h == self.out_features:
                return F.linear(x, self.weight, self.bias)
            return F.linear(x, self.weight[:h, :c], self.bias[:h])
        if c == self.out_features and h == self.in_features:
            return F.linear(x, self.weight, self.bias)
        return F.linear(x, self.weight[:c, :h], self.bias[:c])


class ElasticLayerNorm(nn.Module):
    def __init__(self, src: nn.LayerNorm, state: ElasticState):
        super().__init__()
        self.weight = src.weight
        self.bias = src.bias
        self.eps = src.eps
        self.state = state

    def forward(self, x: Tensor) -> Tensor:
        c = x.shape[-1]
        if self.weight is None:
            return F.layer_norm(x, (c,), None, None, self.eps)
        return F.layer_norm(x, (c,), self.weight[:c], self.bias[:c], self.eps)


class ElasticEmbedding(nn.Embedding):
    def __init__(self, src: nn.Embedding, state: ElasticState):
        super().__init__(src.num_embeddings, src.embedding_dim, padding_idx=src.padding_idx,
                         max_norm=src.max_norm, norm_type=src.norm_type,
                         scale_grad_by_freq=src.scale_grad_by_freq, sparse=src.sparse)
        self.weight = src.weight
        self.state = state

    def forward(self, input: Tensor) -> Tensor:
        c = self.state.hidden_width()
        weight = self.weight if c == self.embedding_dim else self.weight[:, :c]
        return F.embedding(input, weight, self.padding_idx, self.max_norm, self.norm_type,
                           self.scale_grad_by_freq, self.sparse)


class ElasticConv2d(nn.Conv2d):
    def __init__(self, src: nn.Conv2d, state: ElasticState):
        super().__init__(src.in_channels, src.out_channels, src.kernel_size,
                         stride=src.stride, padding=src.padding, dilation=src.dilation,
                         groups=src.groups, bias=src.bias is not None,
                         padding_mode=src.padding_mode)
        self.weight = src.weight
        self.bias = src.bias
        self.state = state

    def forward(self, x: Tensor) -> Tensor:
        c = self.state.hidden_width()
        if c == self.out_channels:
            return super().forward(x)
        weight = self.weight[:c]
        bias = self.bias[:c] if self.bias is not None else None
        return F.conv2d(x, weight, bias, self.stride, self.padding,
                        self.dilation, self.groups)


class ElasticMultiheadAttention(nn.MultiheadAttention):
    def __init__(self, src: nn.MultiheadAttention, state: ElasticState, layer_idx: int):
        if src.batch_first:
            raise NotImplementedError("expected batch_first=False")
        if src.bias_k is not None or src.bias_v is not None:
            raise NotImplementedError("bias_k/bias_v not supported")
        if src.add_zero_attn:
            raise NotImplementedError("add_zero_attn not supported")
        if src.kdim != src.embed_dim or src.vdim != src.embed_dim:
            raise NotImplementedError("only equal q/k/v embed dims are supported")
        super().__init__(
            src.embed_dim, src.num_heads, dropout=src.dropout,
            bias=src.in_proj_bias is not None, batch_first=False,
        )
        self.in_proj_weight = src.in_proj_weight
        self.in_proj_bias = src.in_proj_bias
        self.out_proj = src.out_proj
        self.state = state
        self.layer_idx = layer_idx
        self.force_gather = False

    def forward(
        self,
        query: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
        need_weights: bool = False,
        attn_mask: Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ):
        key = query if key is None else key
        value = key if value is None else value
        c = self.state.hidden_width()
        hd = self.state.head_dim(self.layer_idx)
        D = self.embed_dim
        H = self.num_heads
        hd0 = self.head_dim

        if (
            c == D
            and hd == hd0
            and not self.force_gather
            and not need_weights
            and key_padding_mask is None
            and not is_causal
        ):
            return super().forward(
                query, key, value, key_padding_mask=key_padding_mask,
                need_weights=need_weights, attn_mask=attn_mask,
                average_attn_weights=average_attn_weights, is_causal=is_causal,
            )

        if need_weights:
            raise NotImplementedError("elastic attention does not return weights")
        if key_padding_mask is not None:
            raise NotImplementedError("key_padding_mask not supported")
        if is_causal:
            raise NotImplementedError("pass a causal attn_mask instead of is_causal")

        packed_w = self.in_proj_weight.view(3, H, hd0, D)[:, :, :hd, :c]
        packed_b = None
        if self.in_proj_bias is not None:
            packed_b = self.in_proj_bias.view(3, H, hd0)[:, :, :hd]

        def project(x: Tensor, i: int) -> Tensor:
            w = packed_w[i].reshape(H * hd, c)
            b = packed_b[i].reshape(-1) if packed_b is not None else None
            return F.linear(x, w, b)

        q = project(query, 0)
        k = project(key, 1)
        v = project(value, 2)

        S, B, _ = query.shape
        q = q.reshape(S, B, H, hd).permute(1, 2, 0, 3).reshape(B * H, S, hd)
        k = k.reshape(S, B, H, hd).permute(1, 2, 0, 3).reshape(B * H, S, hd)
        v = v.reshape(S, B, H, hd).permute(1, 2, 0, 3).reshape(B * H, S, hd)

        scores = torch.bmm(q, k.transpose(1, 2)) * (hd ** -0.5)
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask.to(scores.dtype)
        probs = F.softmax(scores, dim=-1)
        if self.dropout > 0.0:
            probs = F.dropout(probs, p=self.dropout, training=self.training)
        ctx = torch.bmm(probs, v)
        ctx = ctx.reshape(B, H, S, hd).permute(2, 0, 1, 3).reshape(S, B, H * hd)

        out_w = self.out_proj.weight.view(D, H, hd0)[:c, :, :hd].reshape(c, H * hd)
        out = F.linear(ctx, out_w, self.out_proj.bias[:c])
        return out, None
