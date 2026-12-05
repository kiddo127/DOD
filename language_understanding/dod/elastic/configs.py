"""Subnet configurations and per-method sampling for the five elastic methods.

Port of ``DOD/deit/elastic/subnets.py`` with the same semantics.
"""

import math
import random
from dataclasses import asdict, dataclass, field

__all__ = [
    "SubnetConfig",
    "full_config",
    "parse_float_list",
    "width_of",
    "make_divisible",
    "snn_configs",
    "usnet_configs",
    "ofa_w_low",
    "ofa_configs",
    "matformer_configs",
    "fjord_config",
    "sample_configs",
    "eval_grid",
]

_METHODS = ("snn", "usnet", "ofa", "matformer", "fjord")


@dataclass(frozen=True)
class SubnetConfig:
    embed_mult: float = 1.0     # residual stream width multiplier
    mlp_mult: float = 1.0       # FFN hidden width multiplier
    head_mult: float = 1.0      # per-head head_dim multiplier
    round_mode: str = "floor"   # floor | round | ceil | make_div
    label: str = field(default="", compare=False)
    # OFA: per-layer multipliers (applied to both FFN hidden and head dim)
    layer_mults: tuple = field(default=None, compare=False, hash=False)

    def key(self):
        base = (f"e{self.embed_mult:.4g}-m{self.mlp_mult:.4g}-"
                f"h{self.head_mult:.4g}-{self.round_mode}")
        if self.layer_mults is not None:
            base += "-L" + ",".join(f"{m:.4g}" for m in self.layer_mults)
        return base

    def as_dict(self):
        return asdict(self)


def full_config():
    return SubnetConfig(1.0, 1.0, 1.0, "floor", "full")


def parse_float_list(s):
    if isinstance(s, (list, tuple)):
        return [float(x) for x in s]
    return [float(x) for x in str(s).split(",") if x.strip() != ""]


def _dedupe(cfgs):
    seen, out = set(), []
    for c in cfgs:
        if c.key() not in seen:
            seen.add(c.key())
            out.append(c)
    return out


# ------------------------------------------------------------------ widths
def make_divisible(v, divisor=8, min_value=1):
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


def width_of(max_dim, mult, mode="floor"):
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


# --------------------------------------------------------------------- SNN
def snn_configs(widths):
    """Slimmable NNs: one global width for residual + FFN + head dim."""
    return [SubnetConfig(w, w, w, "floor", f"snn_w{w:g}")
            for w in sorted(widths, reverse=True)]


# ------------------------------------------------------------------ US-Net
def usnet_configs(w_min, num_sample, rng):
    widths = [1.0, float(w_min)]
    for _ in range(max(0, num_sample - 2)):
        widths.append(rng.uniform(w_min, 1.0))
    return _dedupe([SubnetConfig(w, w, w, "make_div", f"us_w{w:g}") for w in widths])


# --------------------------------------------------------------------- OFA
def ofa_w_low(w_min, epoch, prog_epochs):
    if prog_epochs is None or prog_epochs <= 0:
        return float(w_min)
    return 1.0 - (1.0 - w_min) * min(1.0, max(0.0, epoch / float(prog_epochs)))


def ofa_configs(widths, w_low, n_rand, rng, depth=None):
    allowed = [w for w in sorted(widths) if w >= w_low - 1e-9]
    if not allowed:
        allowed = [max(widths)]
    cfgs = [
        SubnetConfig(1.0, max(allowed), max(allowed), "make_div", f"ofa_w{max(allowed):g}"),
        SubnetConfig(1.0, min(allowed), min(allowed), "make_div", f"ofa_w{min(allowed):g}"),
    ]
    for _ in range(max(0, n_rand)):
        if depth and len(allowed) > 1:
            layer_mults = tuple(rng.choice(allowed) for _ in range(depth))
            cfgs.append(SubnetConfig(1.0, 1.0, 1.0, "make_div", "ofa_rand",
                                     layer_mults=layer_mults))
        elif len(allowed) > 1:
            cfgs.append(SubnetConfig(1.0, rng.choice(allowed), rng.choice(allowed),
                                     "make_div", "ofa_rand"))
    return _dedupe(cfgs)


# --------------------------------------------------------------- MatFormer
def matformer_configs(scales, rng):
    scale = rng.choice(list(scales))
    return [SubnetConfig(1.0, scale, 1.0, "floor", f"mat_{scale:g}")]


# ------------------------------------------------------------------- Fjord
def fjord_config(p):
    return SubnetConfig(p, p, p, "ceil", f"fjord_p{p:g}")


def _fjord_sample(args, rng):
    if getattr(args, "fjord_continuous", False):
        return rng.uniform(float(getattr(args, "w_min", 0.2)), 1.0)
    p_list = parse_float_list(getattr(args, "fjord_p", "0.2,0.4,0.6,0.8,1.0"))
    return rng.choice(p_list)


# -------------------------------------------------------------- dispatcher
def sample_configs(method, epoch, it, args):
    """Subnets forwarded by one optimization step (same RNG rule as DeiT)."""
    seed = int(getattr(args, "seed", 0))
    rng = random.Random((seed * 1000003 + epoch * 100003 + it * 17) & 0x7FFFFFFF)

    if method == "snn":
        return snn_configs(parse_float_list(getattr(args, "widths", "0.25,0.5,0.75,1.0")))
    if method == "usnet":
        return usnet_configs(getattr(args, "w_min", 0.25), getattr(args, "num_sample", 4), rng)
    if method == "ofa":
        w_low = ofa_w_low(getattr(args, "w_min", 0.25), epoch,
                          getattr(args, "prog_epochs", None))
        widths = parse_float_list(getattr(args, "widths", "0.25,0.5,0.75,1.0"))
        depth = getattr(args, "elastic_depth", 0)
        return ofa_configs(widths, w_low, 2, rng, depth=depth)
    if method == "matformer":
        scales = parse_float_list(getattr(args, "matformer_scales", "0.125,0.25,0.5,1.0"))
        return matformer_configs(scales, rng)
    if method == "fjord":
        return [fjord_config(_fjord_sample(args, rng))]
    raise ValueError(f"unknown elastic method: {method}")


def eval_grid(method, args):
    """Subnets swept at evaluation time."""
    widths = parse_float_list(getattr(args, "widths", "0.25,0.5,0.75,1.0"))
    if method == "snn":
        return snn_configs(widths)
    if method == "usnet":
        w_min = float(getattr(args, "w_min", 0.25))
        grid = sorted({round(w_min + 0.1 * i, 2) for i in range(20)
                       if w_min + 0.1 * i <= 1.0 + 1e-9} | set(widths))
        return [SubnetConfig(w, w, w, "make_div", f"us_w{w:g}") for w in grid]
    if method == "ofa":
        return [SubnetConfig(1.0, w, w, "make_div", f"ofa_w{w:g}") for w in sorted(set(widths))]
    if method == "matformer":
        scales = parse_float_list(getattr(args, "matformer_scales", "0.125,0.25,0.5,1.0"))
        return [SubnetConfig(1.0, s, 1.0, "floor", f"mat_{s:g}") for s in scales]
    if method == "fjord":
        return [fjord_config(p) for p in
                parse_float_list(getattr(args, "fjord_p", "0.2,0.4,0.6,0.8,1.0"))]
    raise ValueError(f"unknown elastic method: {method}")
