"""Per-method subnet sampling for DOD and the five elastic training methods.

Ported from ``DOD/deit/elastic/subnets.py`` with the segmentation-specific
dimension set: stage multipliers (4 Swin stages), MLP hidden, per-head head_dim
and UPerNet decoder channels.
"""
import random

from .context import SubnetConfig

__all__ = [
    "full_config",
    "parse_float_list",
    "snn_configs",
    "usnet_configs",
    "ofa_w_low",
    "ofa_configs",
    "matformer_configs",
    "fjord_config",
    "dod_core_width",
    "dod_subnet",
    "dod_config",
    "sample_configs",
    "eval_grid",
    "extra_grid",
    "is_full",
    "method_needs_teacher",
]

NUM_STAGES = 4


def full_config():
    return SubnetConfig((1.0,) * NUM_STAGES, 1.0, 1.0, 1.0, "floor", "full")


def is_full(cfg):
    return (cfg.label == "full"
            or (all(m >= 1 - 1e-9 for m in cfg.stage_mults)
                and cfg.mlp_mult >= 1 - 1e-9 and cfg.head_mult >= 1 - 1e-9
                and cfg.decoder_mult >= 1 - 1e-9
                and cfg.layer_mlp_mults is None))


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


def _global(w, round_mode="floor", label=None):
    return SubnetConfig((w,) * NUM_STAGES, w, w, w, round_mode,
                        label or f"w{w:g}")


# --------------------------------------------------------------------- SNN
def snn_configs(widths):
    """Slimmable NNs: one global width for every elastic dimension."""
    out = [_global(w, "floor", f"snn_w{w:g}")
           for w in sorted(widths, reverse=True)]
    return _dedupe(out)


# ------------------------------------------------------------------ US-Net
def usnet_configs(w_min, num_sample, rng):
    widths = [1.0, float(w_min)]
    for _ in range(max(0, num_sample - 2)):
        widths.append(rng.uniform(w_min, 1.0))
    return _dedupe([_global(w, "make_div", f"us_w{w:g}") for w in widths])


# --------------------------------------------------------------------- OFA
def ofa_w_low(w_min, it, prog_iters):
    if not prog_iters or prog_iters <= 0:
        return float(w_min)
    return 1.0 - (1.0 - w_min) * min(1.0, max(0.0, it / float(prog_iters)))


def ofa_configs(widths, w_low, n_rand, rng):
    """Internal-width-only subnets (embed / decoder fixed at 1.0)."""
    allowed = [w for w in sorted(widths) if w >= w_low - 1e-9] or [max(widths)]
    cfgs = []

    def uniform(w, label):
        return SubnetConfig((1.0,) * NUM_STAGES, w, w, w, "make_div", label)

    cfgs.append(uniform(max(allowed), f"ofa_w{max(allowed):g}"))
    cfgs.append(uniform(min(allowed), f"ofa_w{min(allowed):g}"))
    if len(allowed) > 1:
        for _ in range(max(0, n_rand)):
            layer = tuple(rng.choice(allowed) for _ in range(12))
            cfgs.append(
                SubnetConfig((1.0,) * NUM_STAGES, 1.0, 1.0,
                             rng.choice(allowed), "make_div",
                             "ofa_rand", layer_mlp_mults=layer,
                             layer_head_mults=layer))
    return _dedupe(cfgs)


# --------------------------------------------------------------- MatFormer
def matformer_configs(scales, rng, ecfg=None):
    """One nested FFN scale for the whole model (reference repo semantics)."""
    s = rng.choice(list(scales))
    # original MatFormer nests the FFN only; our segmentation extension also
    # nests the UPerNet decoder unless matformer_decoder=False
    dec = s if (ecfg is None or ecfg.get("matformer_decoder", True)) else 1.0
    return [SubnetConfig((1.0,) * NUM_STAGES, s, 1.0, dec, "floor",
                         f"mat_{s:g}")]


# --------------------------------------- DOD (Dimension-Ordered Dropout)
# Original deit-dod: sample the integer per-head width w uniformly in
# [core, head_dim].  The FFN hidden width (4*H*w) and the UPerNet decoder
# channels follow the same ratio w/head_dim, while attention keeps the
# original head_dim**-0.5 scale.
def dod_core_width(ecfg):
    """Minimum per-head width (kernel_ratio is the *core* fraction)."""
    head_dim = int(ecfg.get("head_dim", 32))
    leaf = max(1, int(head_dim * (1.0 - float(ecfg.get("kernel_ratio", 0.125)))))
    return head_dim - leaf


def dod_subnet(ecfg, w):
    """Original DOD subnet: integer head width w in [core, head_dim]."""
    head_dim = int(ecfg.get("head_dim", 32))
    w = int(max(dod_core_width(ecfg), min(head_dim, int(w))))
    r = w / head_dim
    dec = r if ecfg.get("dod_decoder", True) else 1.0
    return SubnetConfig((1.0,) * NUM_STAGES, r, r, dec, "round",
                        f"dod_w{w}", attn_scale=str(ecfg.get("attn_scale", "orig")))


def dod_config(ecfg, it):
    """Uniform integer width in [core, head_dim]; no full-width anchors."""
    seed = int(ecfg.get("seed", 0))
    rng = random.Random((seed * 1000003 + it * 17) & 0x7FFFFFFF)
    head_dim = int(ecfg.get("head_dim", 32))
    return dod_subnet(ecfg, rng.randint(dod_core_width(ecfg), head_dim))


# ------------------------------------------------------------------- FjORD
def fjord_config(p):
    return _global(p, "ceil", f"fjord_p{p:g}")


def _fjord_sample(ecfg, rng):
    if ecfg.get("fjord_continuous", False):
        return rng.uniform(float(ecfg.get("w_min", 0.2)), 1.0)
    return rng.choice(parse_float_list(ecfg.get("fjord_p", "0.2,0.4,0.6,0.8,1.0")))


# -------------------------------------------------------------- dispatcher
def sample_configs(ecfg, it):
    """Subnets for one optimisation step; seeded by (seed, iteration)."""
    method = ecfg["method"]
    seed = int(ecfg.get("seed", 0))
    rng = random.Random((seed * 1000003 + it * 17) & 0x7FFFFFFF)

    if method == "snn":
        return snn_configs(parse_float_list(ecfg.get("widths",
                                                     "0.25,0.5,0.75,1.0")))
    if method == "usnet":
        return usnet_configs(float(ecfg.get("w_min", 0.25)),
                             int(ecfg.get("num_sample", 4)), rng)
    if method == "ofa":
        w_low = ofa_w_low(float(ecfg.get("w_min", 0.25)), it,
                          int(ecfg.get("prog_iters", 0)))
        widths = parse_float_list(ecfg.get("widths", "0.25,0.5,0.75,1.0"))
        return ofa_configs(widths, w_low, int(ecfg.get("num_sample", 4)) - 2,
                           rng)
    if method == "matformer":
        scales = parse_float_list(
            ecfg.get("matformer_scales", "0.125,0.25,0.5,1.0"))
        return matformer_configs(scales, rng, ecfg)
    if method == "fjord":
        return [fjord_config(_fjord_sample(ecfg, rng))]
    if method == "dod":
        return [dod_config(ecfg, it)]
    raise ValueError(f"unknown elastic method: {method}")


def method_needs_teacher(method):
    return method in ("usnet", "ofa", "fjord")


# ---------------------------------------------------------------- eval grids
def eval_grid(method, ecfg):
    widths = parse_float_list(ecfg.get("widths", "0.25,0.5,0.75,1.0"))
    if method == "snn":
        return snn_configs(widths)
    if method == "usnet":
        w_min = float(ecfg.get("w_min", 0.25))
        grid = sorted({round(w_min + 0.1 * i, 2) for i in range(20)
                       if w_min + 0.1 * i <= 1.0 + 1e-9} | set(widths))
        return [_global(w, "make_div", f"us_w{w:g}") for w in grid]
    if method == "ofa":
        return [SubnetConfig((1.0,) * NUM_STAGES, w, w, w, "make_div",
                             f"ofa_w{w:g}") for w in sorted(set(widths))]
    if method == "matformer":
        scales = parse_float_list(
            ecfg.get("matformer_scales", "0.125,0.25,0.5,1.0"))
        dec = 1.0 if not ecfg.get("matformer_decoder", True) else None
        return [SubnetConfig((1.0,) * NUM_STAGES, s, 1.0,
                             s if dec is None else dec, "floor",
                             f"mat_{s:g}") for s in scales]
    if method == "fjord":
        return [fjord_config(p) for p in
                parse_float_list(ecfg.get("fjord_p", "0.2,0.4,0.6,0.8,1.0"))]
    if method == "dod":
        ws = ecfg.get("dod_ws", [4, 8, 12, 16, 20, 24, 28, 32])
        return [dod_subnet(ecfg, w) for w in ws]
    raise ValueError(f"unknown elastic method: {method}")


def extra_grid(method, ecfg):
    """Extra probe subnets for the mIoU-vs-MACs plot (all >= ~40 G MACs).

    Filled markers on the plot = a width the method trains; hollow = an
    untrained probe.  DOD and US-Net train dense width families, so their
    probes are also filled.
    """
    if method == "snn":
        return [_global(w, "floor", f"snn_x{w:g}") for w in
                (0.55, 0.6, 0.65, 0.7, 0.8, 0.85, 0.9, 0.95)]
    if method == "usnet":
        return [_global(w, "make_div", f"us_x{w:g}") for w in
                (0.475, 0.525, 0.575, 0.625, 0.675, 0.725, 0.775, 0.825,
                 0.875, 0.925, 0.975)]
    if method == "ofa":
        return [SubnetConfig((1.0,) * NUM_STAGES, w, w, w, "make_div",
                             f"ofa_x{w:g}") for w in
                (0.55, 0.6, 0.65, 0.7, 0.8, 0.85, 0.9, 0.95)]
    if method == "fjord":
        return [fjord_config(p) for p in
                (0.45, 0.5, 0.55, 0.65, 0.7, 0.75, 0.85, 0.9, 0.95)]
    if method == "matformer":
        dec = 1.0 if not ecfg.get("matformer_decoder", True) else None
        return [SubnetConfig((1.0,) * NUM_STAGES, s, 1.0,
                             s if dec is None else dec, "floor",
                             f"mat_x{s:g}")
                for s in (0.015625, 0.0625, 0.1875, 0.3125, 0.375, 0.4375,
                          0.5625, 0.625, 0.75, 0.875)]
    if method == "dod":
        ws = ecfg.get("dod_ws", [4, 8, 12, 16, 20, 24, 28, 32])
        return [dod_subnet(ecfg, w) for w in range(13, 32) if w not in ws]
    return []
