"""Width-sliced Linear layers for DOD-RoBERTa.

Each ``DODLinear`` wraps an existing ``nn.Linear`` by *reusing its parameters*,
so state_dict keys stay identical to plain HF RoBERTa.  Slicing happens inside
``forward`` (structured: per-head prefix for attention, contiguous prefix for
FFN), exactly like the reference DeiT DOD implementation::

    q/k/v        : rows selected by the per-head boolean mask
    attn.output  : columns selected by the same mask
    intermediate : rows [:4*H*width], bias [:4*H*width]
    output       : columns [:4*H*width]

Both ``index_select`` and ``narrow`` backpropagate dense gradients into the full
parameter (zeros on unsliced rows/cols), so decoupled weight decay keeps acting
on unused weights -- matching DOD's optimizer behavior.
"""

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .width import DODWidthState


class DODLinear(nn.Linear):
    ROLES = ("attn_out", "ffn_in", "ffn_out")

    def __init__(self, src: nn.Linear, state: DODWidthState, role: str):
        if role not in self.ROLES:
            raise ValueError(f"unknown role {role}")
        super().__init__(src.in_features, src.out_features, bias=src.bias is not None)
        self.weight = src.weight
        self.bias = src.bias
        self.dod_role = role
        self.dod_state = state

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, dod_role={self.dod_role}"

    def forward(self, x: Tensor) -> Tensor:
        state = self.dod_state
        width = state.head_width
        # Fast path only when *this* role is at full width.
        if width == state.head_dim and state.active_heads == state.num_heads:
            if self.dod_role == "ffn_in":
                if state.ffn_point >= self.out_features:
                    return F.linear(x, self.weight, self.bias)
            elif self.dod_role == "ffn_out":
                if state.ffn_point >= self.in_features:
                    return F.linear(x, self.weight, self.bias)
            else:
                return F.linear(x, self.weight, self.bias)

        if self.dod_role == "attn_out":
            point = width * state.num_heads
            if state.layout == "hub":  # weights pre-permuted: kept columns are a prefix
                return F.linear(x, self.weight[:, :point], self.bias)
            mask = state.attn_row_mask(self.weight.device)
            return F.linear(x, self.weight[:, mask], self.bias)
        if self.dod_role == "ffn_in":
            point = state.ffn_point
            return F.linear(x, self.weight[:point], self.bias[:point])
        # ffn_out
        point = state.ffn_point
        return F.linear(x, self.weight[:, :point], self.bias)
