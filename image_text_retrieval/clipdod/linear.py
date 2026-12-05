"""Width-sliced FFN Linear layers.

Reuses the original nn.Linear parameters in place so state_dict keys stay
identical to a plain OpenCLIP checkpoint.  Only the two FFN projections are
wrapped; the QuickGELU activation is untouched.
"""

from __future__ import annotations

import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .width import TowerWidth


class DODLinear(nn.Linear):
    ROLES = ("ffn_in", "ffn_out")

    def __init__(self, src: nn.Linear, tower: TowerWidth, role: str):
        if role not in self.ROLES:
            raise ValueError(f"unknown role {role}")
        super().__init__(src.in_features, src.out_features, bias=src.bias is not None)
        self.weight = src.weight
        self.bias = src.bias
        self.dod_role = role
        self.tower = tower

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, dod_role={self.dod_role}"

    def forward(self, x: Tensor) -> Tensor:
        point = self.tower.ffn_point
        if self.dod_role == "ffn_in":
            if point >= self.out_features:
                return F.linear(x, self.weight, self.bias)
            return F.linear(x, self.weight[:point], self.bias[:point])
        if point >= self.in_features:
            return F.linear(x, self.weight, self.bias)
        return F.linear(x, self.weight[:, :point], self.bias)
