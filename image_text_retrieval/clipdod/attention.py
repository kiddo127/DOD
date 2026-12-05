"""Per-head width-sliced multi-head attention for OpenCLIP.

Wraps/reuses an ``nn.MultiheadAttention``'s packed ``in_proj_weight``,
``in_proj_bias`` and ``out_proj`` so state_dict keys stay identical.  At full
width the original module is called directly, guaranteeing bit-identical
behaviour with plain OpenCLIP.  At reduced width only the first ``width``
channels of every head are kept:

    q/k/v rows  : head-major index  h*head_dim + d,  d < width
    attn output : the same head-major index on out_proj input columns

The attention scale is the full ``head_dim ** -0.5`` at every width (DOD
convention: the scale does not shrink with the active head width).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .width import TowerWidth


class DODMultiheadAttention(nn.MultiheadAttention):
    def __init__(self, src: nn.MultiheadAttention, tower: TowerWidth):
        if src.batch_first:
            raise NotImplementedError("DOD attention expects batch_first=False")
        super().__init__(
            src.embed_dim,
            src.num_heads,
            dropout=src.dropout,
            bias=src.in_proj_bias is not None,
            add_bias_kv=src.bias_k is not None,
            add_zero_attn=src.add_zero_attn,
            kdim=src.kdim,
            vdim=src.vdim,
            batch_first=False,
        )
        self.in_proj_weight = src.in_proj_weight
        self.in_proj_bias = src.in_proj_bias
        self.out_proj = src.out_proj
        self.tower = tower
        self.scale = self.head_dim ** -0.5
        # test hook: force the gather path even at full width
        self.force_gather = False

    def _project(self, x: Tensor, offset: int, idx: Tensor) -> Tensor:
        D = self.embed_dim
        weight = self.in_proj_weight[offset : offset + D].index_select(0, idx)
        bias = None
        if self.in_proj_bias is not None:
            bias = self.in_proj_bias[offset : offset + D].index_select(0, idx)
        return F.linear(x, weight, bias)

    def forward(
        self,
        query: Tensor,
        key: Tensor | None = None,
        value: Tensor | None = None,
        key_padding_mask: Tensor | None = None,
        need_weights: bool = True,
        attn_mask: Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ):
        key = query if key is None else key
        value = key if value is None else value
        width = self.tower.head_width

        full = width == self.head_dim
        if (
            full
            and not self.force_gather
            and not need_weights
            and key_padding_mask is None
            and not is_causal
        ):
            return super().forward(
                query,
                key,
                value,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                attn_mask=attn_mask,
                average_attn_weights=average_attn_weights,
                is_causal=is_causal,
            )

        if need_weights:
            raise NotImplementedError("DOD attention does not return attention weights")
        if key_padding_mask is not None:
            raise NotImplementedError("key_padding_mask is not supported")
        if is_causal:
            raise NotImplementedError("pass a causal attn_mask instead of is_causal")

        S, B, E = query.shape
        D = self.embed_dim
        H = self.num_heads
        idx = self.tower.attn_index(query.device)

        q = self._project(query, 0, idx)
        k = self._project(key, D, idx)
        v = self._project(value, 2 * D, idx)

        q = q.reshape(S, B, H, width).permute(1, 2, 0, 3).reshape(B * H, S, width)
        k = k.reshape(S, B, H, width).permute(1, 2, 0, 3).reshape(B * H, S, width)
        v = v.reshape(S, B, H, width).permute(1, 2, 0, 3).reshape(B * H, S, width)

        scores = torch.bmm(q, k.transpose(1, 2)) * self.scale
        if attn_mask is not None:
            if attn_mask.dtype == torch.bool:
                scores = scores.masked_fill(attn_mask, float("-inf"))
            else:
                scores = scores + attn_mask.to(scores.dtype)
        attn = F.softmax(scores, dim=-1)
        if self.dropout > 0.0:
            attn = F.dropout(attn, p=self.dropout, training=self.training)
        out = torch.bmm(attn, v)

        out = out.reshape(B, H, S, width).permute(2, 0, 1, 3).reshape(S, B, H * width)
        out = F.linear(out, self.out_proj.weight[:, idx], self.out_proj.bias)
        return out, None
