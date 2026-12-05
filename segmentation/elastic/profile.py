"""Active parameter count and FLOP measurement for elastic subnets.

Used to (a) report params/MACs in the subnet sweep and (b) derive the
compute-matched number of training iterations per method.
"""
import torch
import torch.nn as nn

from .context import full_config, set_subnet
from .subnets import (eval_grid, fjord_config, parse_float_list, sample_configs,
                      snn_configs)


@torch.no_grad()
def forward_flops(model, size=(512, 512)):
    """Forward FLOPs of backbone + both heads for the active subnet."""
    from torch.utils.flop_counter import FlopCounterMode

    device = next(model.parameters()).device
    x = torch.randn(1, 3, size[0], size[1], device=device)
    with FlopCounterMode(display=False) as counter:
        feats = model.backbone(x)
        model.decode_head.forward(feats)
        if getattr(model, 'auxiliary_head', None) is not None:
            model.auxiliary_head.forward(feats)
    return counter.get_total_flops()


def active_params(model, cfg=None):
    """Parameter / buffer elements actually used by the active subnet.

    Computed analytically from the slicing rules (forward hooks would miss the
    Linear layers whose parent forward was replaced, e.g. qkv / proj /
    PatchMerging.reduction).
    """
    from .context import (block_head_mult, block_mlp_mult, get_ctx, stage_dim,
                          width_of)

    ctx = get_ctx() if cfg is None else cfg
    set_subnet(ctx)
    bb = model.backbone
    dims = list(bb.num_features)

    params = buffers = 0
    a0 = stage_dim(dims[0], 0)
    p0 = bb.patch_embed.projection
    params += a0 * p0.in_channels * p0.kernel_size[0] * p0.kernel_size[1]
    params += a0 if p0.bias is not None else 0
    params += 2 * a0  # patch_embed.norm

    gi = 0
    for i, stage in enumerate(bb.stages):
        a = stage_dim(dims[i], i)
        for blk in stage.blocks:
            H = blk.attn.w_msa.num_heads
            hd0 = dims[i] // H
            hd = width_of(hd0, block_head_mult(gi), ctx.round_mode)
            h = width_of(blk.ffn.layers[0][0].out_features,
                         block_mlp_mult(gi), ctx.round_mode)
            params += 2 * a  # norm1
            params += 3 * H * hd * a + 3 * H * hd  # qkv
            params += a * H * hd + a  # proj
            params += 2 * a  # norm2
            params += h * a + h  # fc1
            params += a * h + a  # fc2
            params += 169 * H  # bias table (heads never sliced)
            gi += 1
        if stage.downsample is not None:
            a_next = stage_dim(dims[i + 1], i + 1)
            params += 2 * 4 * a  # downsample.norm
            params += a_next * 4 * a  # reduction (no bias)
    for i in range(len(dims)):
        params += 2 * stage_dim(dims[i], i)  # norm{i}

    dh = model.decode_head
    d = width_of(dh.channels, ctx.decoder_mult, ctx.round_mode)
    a = [stage_dim(dims[i], i) for i in range(len(dims))]
    n_cls = dh.conv_seg.out_channels
    for j, lat in enumerate(dh.lateral_convs):
        params += d * a[j] + d + 2 * d
        buffers += 2 * d
    for psp in dh.psp_modules:
        params += d * a[-1] + d + 2 * d
        buffers += 2 * d
    params += d * (a[-1] + 4 * d) * 9 + d + 2 * d  # 3x3 bottleneck
    buffers += 2 * d
    for _ in dh.fpn_convs:
        params += d * d * 9 + d + 2 * d
        buffers += 2 * d
    params += d * (4 * d) * 9 + d + 2 * d
    buffers += 2 * d
    params += n_cls * d + n_cls

    ah = getattr(model, 'auxiliary_head', None)
    if ah is not None:
        d_aux = width_of(ah.channels, ctx.decoder_mult, ctx.round_mode)
        a_aux = a[ah.in_index] if isinstance(ah.in_index, int) else a[ah.in_index[0]]
        n_aux = ah.conv_seg.out_channels
        params += d_aux * a_aux * 9 + d_aux + 2 * d_aux
        buffers += 2 * d_aux
        params += n_aux * d_aux + n_aux

    return int(params), int(buffers)


def method_cost(model, ecfg, max_iters, size=(512, 512), draws=16):
    """Per-iteration training FLOPs (expectation) and the compute-matched
    iteration count relative to a baseline iteration.

    Uses the *sampling distribution* of each method instead of a small probe
    set: probing ``it = k * max_iters / draws`` aliases with DOD's
    full-anchor period (every K iterations) and can miss narrow subnets.
    """
    from .context import SubnetConfig
    from .subnets import (dod_subnet, fjord_config, parse_float_list,
                          snn_configs)

    method = ecfg['method']
    full = forward_flops(model, size)
    cache = {}

    def M(sc):
        key = sc.key()
        if key not in cache:
            set_subnet(sc)
            cache[key] = forward_flops(model, size)
        return cache[key]

    student = 0.0
    teacher = 0.0
    if method == 'snn':
        for sc in snn_configs(parse_float_list(
                ecfg.get('widths', '0.25,0.5,0.75,1.0'))):
            student += M(sc)
    elif method == 'usnet':
        w_min = float(ecfg.get('w_min', 0.25))
        ns = int(ecfg.get('num_sample', 4))
        student += M(_global_cfg(1.0, 'make_div')) + M(_global_cfg(w_min, 'make_div'))
        grid = [w_min + (1.0 - w_min) * (i + 0.5) / draws for i in range(draws)]
        student += (ns - 2) * sum(M(_global_cfg(w, 'make_div'))
                                  for w in grid) / len(grid)
    elif method == 'matformer':
        scales = parse_float_list(ecfg.get('matformer_scales',
                                           '0.125,0.25,0.5,1.0'))
        dec = 1.0 if not ecfg.get('matformer_decoder', True) else None
        student += sum(M(SubnetConfig((1.0,) * 4, s, 1.0,
                                      s if dec is None else dec, 'floor',
                                      f'm{s}')) for s in scales) / len(scales)
    elif method == 'fjord':
        if ecfg.get('fjord_continuous', False):
            lo = float(ecfg.get('w_min', 0.2))
            ps = [lo + (1.0 - lo) * (i + 0.5) / draws for i in range(draws)]
        else:
            ps = parse_float_list(ecfg.get('fjord_p', '0.2,0.4,0.6,0.8,1.0'))
        student += sum(M(fjord_config(p)) for p in ps) / len(ps)
        teacher += full * sum(1 for p in ps if p < 1.0 - 1e-9) / len(ps)
    elif method == 'ofa':
        its = [int((k + 0.5) * max_iters / draws) for k in range(draws)]
        total = 0.0
        for it in its:
            total += sum(M(c) for c in sample_configs(dict(ecfg), it))
        student = total / len(its)
    elif method == 'dod':
        from .subnets import dod_core_width, dod_subnet
        head_dim = int(ecfg.get('head_dim', 32))
        ws = range(dod_core_width(ecfg), head_dim + 1)
        student = sum(M(dod_subnet(ecfg, w)) for w in ws) / len(ws)
    else:
        raise ValueError(f'unknown elastic method: {method}')

    method_step = 3.0 * student + teacher
    baseline_step = 3.0 * full
    matched = int(20000 * baseline_step / method_step)
    set_subnet(full_config())
    return {
        'full_flops': float(full),
        'student_flops_per_iter': float(student),
        'teacher_flops_per_iter': float(teacher),
        'step_flops': float(method_step),
        'baseline_step_flops': float(baseline_step),
        'matched_iters': matched,
        'cost_vs_baseline': float(method_step / baseline_step),
    }


def _global_cfg(w, mode, label=None):
    from .context import SubnetConfig
    return SubnetConfig((w,) * 4, w, w, w, mode, label or f'w{w:g}')


def sweep(model, method, ecfg):
    """FLOPs / active params for every subnet of the evaluation grid."""
    rows = []
    for sc in eval_grid(method, ecfg):
        set_subnet(sc)
        flops = forward_flops(model, (512, 512))
        params, buffers = active_params(model)
        rows.append({
            'label': sc.label,
            'cfg': sc.as_dict(),
            'flops': float(flops),
            'macs_g': float(flops) / 2e9,
            'params_m': (params + buffers) / 1e6,
        })
    set_subnet(full_config())
    return rows
