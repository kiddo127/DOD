"""Analytic MACs for CLIP ViT-B/16 at a given subnet width.

Counts matmul/conv multiply-adds for one image + one text forward (no batch
interaction).  LayerNorm/elementwise ops are excluded; the ratios used for the
elastic-method plots are dominated by the counted matmuls.
"""

from __future__ import annotations

from .elastic.configs import SubnetConfig, full_config, width_of

V_MAX, V_HEADS, V_FFN, V_LAYERS, V_TOKENS = 768, 12, 3072, 12, 197
V_GRID, V_PATCH, V_IN, OUT_DIM = 14, 16, 3, 512
T_MAX, T_HEADS, T_FFN, T_LAYERS, T_TOKENS = 512, 8, 2048, 12, 77


def _tower(max_hidden, heads, ffn, layers, tokens, c, head_mults, ffn_mults,
           round_mode: str = "floor", conv: bool = False) -> int:
    total = 0
    if conv:
        total += c * V_IN * V_PATCH * V_PATCH * V_GRID * V_GRID
    hd_full = max_hidden // heads
    for i in range(layers):
        hd = width_of(hd_full, head_mults[i], round_mode)
        h = width_of(ffn, ffn_mults[i], round_mode)
        total += 3 * (heads * hd) * c * tokens          # q/k/v
        total += 2 * heads * tokens * tokens * hd       # qk^T + probs @ v
        total += c * (heads * hd) * tokens              # attention output
        total += 2 * h * c * tokens                     # FFN up/down
    total += c * OUT_DIM                                # proj / text_projection
    return total


def elastic_macs(cfg: SubnetConfig) -> int:
    c_v = width_of(V_MAX, cfg.embed_mult, cfg.round_mode)
    c_t = width_of(T_MAX, cfg.embed_mult, cfg.round_mode)
    if cfg.layer_mults is not None:
        head_v = list(cfg.layer_mults)
        ffn_v = list(cfg.layer_mults)
        head_t = list(cfg.layer_mults)
        ffn_t = list(cfg.layer_mults)
    else:
        head_v = [cfg.head_mult] * V_LAYERS
        ffn_v = [cfg.mlp_mult] * V_LAYERS
        head_t = [cfg.head_mult] * T_LAYERS
        ffn_t = [cfg.mlp_mult] * T_LAYERS
    return (
        _tower(V_MAX, V_HEADS, V_FFN, V_LAYERS, V_TOKENS, c_v, head_v, ffn_v,
               round_mode=cfg.round_mode, conv=True)
        + _tower(T_MAX, T_HEADS, T_FFN, T_LAYERS, T_TOKENS, c_t, head_t, ffn_t,
                 round_mode=cfg.round_mode)
    )


def dod_macs(head_width: int) -> int:
    """DOD dimension-prefix subnet: residual fixed, per-head dim = head_width, FFN coupled."""
    c_v, c_t = V_MAX, T_MAX
    h_v = head_width * V_HEADS * 4
    h_t = head_width * T_HEADS * 4
    head_scale = head_width / 64.0
    return (
        _tower(V_MAX, V_HEADS, V_FFN, V_LAYERS, V_TOKENS, c_v,
               [head_scale] * V_LAYERS, [h_v / V_FFN] * V_LAYERS, conv=True)
        + _tower(T_MAX, T_HEADS, T_FFN, T_LAYERS, T_TOKENS, c_t,
                 [head_scale] * T_LAYERS, [h_t / T_FFN] * T_LAYERS)
    )


def full_macs() -> int:
    return elastic_macs(full_config())
