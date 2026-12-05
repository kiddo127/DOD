"""Global elastic-width context and width helpers.

All elastic forward overrides read the active subnet from this module, so a
single ``set_subnet`` updates the whole graph.  Widths are always prefixes of
the max-width parameters held by the modules.
"""
import math
from dataclasses import dataclass, replace
from typing import Optional, Tuple

__all__ = [
    "SubnetConfig",
    "full_config",
    "set_subnet",
    "get_ctx",
    "width_of",
    "make_divisible",
    "stage_dim",
    "block_mlp_mult",
    "block_head_mult",
]

_MAKE_DIVISOR = 8


def make_divisible(v, divisor=_MAKE_DIVISOR, min_value=1):
    """Same rule as slimmable_networks/models/slimmable_ops.py."""
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def width_of(max_dim, mult, mode="floor"):
    """Active width for a dimension of size ``max_dim`` scaled by ``mult``."""
    if mult is None or mult >= 1.0 - 1e-9:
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


@dataclass(frozen=True)
class SubnetConfig:
    """One subnet of the supernet.

    stage_mults: per-stage residual-stream multiplier (Swin-T has 4 stages).
    mlp_mult / head_mult: global FFN-hidden / per-head-dim multipliers.
    decoder_mult: UPerNet decoder channel multiplier.
    layer_mlp_mults / layer_head_mults: optional per-block overrides used by
        OFA's per-layer width sampling (flattened block index 0..11).
    """

    stage_mults: Tuple[float, ...] = (1.0, 1.0, 1.0, 1.0)
    mlp_mult: float = 1.0
    head_mult: float = 1.0
    decoder_mult: float = 1.0
    round_mode: str = "floor"
    label: str = ""
    layer_mlp_mults: Optional[Tuple[float, ...]] = None
    layer_head_mults: Optional[Tuple[float, ...]] = None
    # DOD keeps the original head_dim**-0.5 attention scale ("orig"); the five
    # elastic-width methods rescale to the active head dim ("rescale").
    attn_scale: str = "rescale"

    def key(self):
        base = (
            f"s{','.join(f'{m:.4g}' for m in self.stage_mults)}"
            f"-m{self.mlp_mult:.4g}-h{self.head_mult:.4g}"
            f"-d{self.decoder_mult:.4g}-{self.round_mode}"
        )
        if self.layer_mlp_mults is not None:
            base += "-L" + ",".join(f"{m:.4g}" for m in self.layer_mlp_mults)
        return base

    def as_dict(self):
        return {
            "label": self.label,
            "stage_mults": list(self.stage_mults),
            "mlp_mult": self.mlp_mult,
            "head_mult": self.head_mult,
            "decoder_mult": self.decoder_mult,
            "round_mode": self.round_mode,
            "layer_mlp_mults": (list(self.layer_mlp_mults)
                                if self.layer_mlp_mults is not None else None),
            "layer_head_mults": (list(self.layer_head_mults)
                                 if self.layer_head_mults is not None else None),
            "attn_scale": self.attn_scale,
        }


_FULL = SubnetConfig()

_CTX = _FULL


def full_config():
    return _FULL


def set_subnet(cfg: SubnetConfig):
    global _CTX
    _CTX = cfg if cfg is not None else _FULL


def get_ctx() -> SubnetConfig:
    return _CTX


def stage_dim(max_dim, stage_idx):
    return width_of(max_dim, _CTX.stage_mults[stage_idx], _CTX.round_mode)


def block_mlp_mult(block_idx):
    if _CTX.layer_mlp_mults is not None:
        return _CTX.layer_mlp_mults[block_idx]
    return _CTX.mlp_mult


def block_head_mult(block_idx):
    if _CTX.layer_head_mults is not None:
        return _CTX.layer_head_mults[block_idx]
    return _CTX.head_mult


def with_label(cfg: SubnetConfig, label: str) -> SubnetConfig:
    return replace(cfg, label=label)
