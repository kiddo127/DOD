"""Smoke tests for the elastic Swin-T + UPerNet implementation.

Run from the project root:
    python -m elastic.smoke_test --device cuda:0
"""
import argparse
import copy
import os

import torch
import torch.nn.functional as F

CONFIG = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'configs/swin_tiny_upernet_ade20k_512x512.py')


def _build(device):
    from mmengine.config import Config
    from mmengine.registry import init_default_scope
    init_default_scope('mmseg')
    from mmengine.registry import MODELS

    cfg = Config.fromfile(CONFIG)
    cfg.model.backbone.init_cfg = None
    model = MODELS.build(cfg.model).to(device)
    return model


def _check(name, cond, detail=''):
    status = 'PASS' if cond else 'FAIL'
    print(f'[{status}] {name} {detail}')
    if not cond:
        raise AssertionError(name)


def test_full_width_equivalence(device):
    from elastic import apply_elastic, full_config, set_subnet

    base = _build(device)
    elastic = copy.deepcopy(base)
    apply_elastic(elastic)
    base.eval(); elastic.eval()
    set_subnet(full_config())
    x = torch.randn(1, 3, 256, 256, device=device)
    with torch.no_grad():
        fb, fe = base.backbone(x), elastic.backbone(x)
        db = base.decode_head.forward(fb)
        de = elastic.decode_head.forward(fe)
        ab = base.auxiliary_head.forward(fb)
        ae = elastic.auxiliary_head.forward(fe)
    _check('backbone full-width equal', max((a - b).abs().max().item()
                                            for a, b in zip(fb, fe)) < 1e-6)
    _check('decode full-width equal',
           (db - de).abs().max().item() < 1e-6,
           f'diff={(db - de).abs().max().item():.2e}')
    _check('aux full-width equal', (ab - ae).abs().max().item() < 1e-6)


def test_subnet_shapes_and_params(device):
    from elastic import SubnetConfig, apply_elastic, full_config, set_subnet
    from elastic.profile import active_params

    model = _build(device)
    apply_elastic(model)
    model.eval()
    x = torch.randn(1, 3, 256, 256, device=device)
    set_subnet(full_config())
    p_full, _ = active_params(model)
    sets = {
        'half': SubnetConfig((0.5,) * 4, 0.5, 0.5, 0.5, 'floor', 'half'),
        'tiny': SubnetConfig((0.25,) * 4, 0.25, 0.25, 0.25, 'ceil', 'tiny'),
    }
    with torch.no_grad():
        for name, sc in sets.items():
            set_subnet(sc)
            feats = model.backbone(x)
            logits = model.decode_head.forward(feats)
            aux = model.auxiliary_head.forward(feats)
            p, _ = active_params(model)
            _check(f'{name} logits shape', tuple(logits.shape) == (1, 150, 64, 64),
                   str(tuple(logits.shape)))
            _check(f'{name} aux shape', tuple(aux.shape) == (1, 150, 16, 16))
            _check(f'{name} params decrease', p < p_full, f'{p} < {p_full}')
    set_subnet(full_config())


def test_gradient_coverage(device):
    from elastic import apply_elastic, set_subnet
    from elastic.context import SubnetConfig
    from elastic.losses import ce_at_gt, stack_gt
    from mmseg.structures import SegDataSample
    from mmengine.structures import PixelData

    model = _build(device)
    apply_elastic(model)
    model.train()
    x = torch.randn(2, 3, 256, 256, device=device)
    gt = torch.randint(0, 150, (2, 256, 256), device=device)
    samples = []
    for i in range(2):
        s = SegDataSample()
        s.gt_sem_seg = PixelData(data=gt[i].clone())
        samples.append(s)
    set_subnet(SubnetConfig((0.5,) * 4, 0.5, 0.5, 0.5, 'floor', 'half'))
    feats = model.backbone(x)
    loss = ce_at_gt(model.decode_head.forward(feats), gt)
    loss = loss + 0.4 * ce_at_gt(model.auxiliary_head.forward(feats), gt)
    loss.backward()
    no_grad = [n for n, p in model.named_parameters() if p.grad is None]
    _check('all params receive grad', len(no_grad) == 0, str(no_grad[:5]))
    grads_ok = True
    for key in ('backbone.stages.0.blocks.0.attn.w_msa.qkv.weight',
                'backbone.stages.2.blocks.5.ffn.layers.1.weight',
                'backbone.stages.1.downsample.reduction.weight',
                'decode_head.conv_seg.weight',
                'auxiliary_head.conv_seg.weight'):
        g = dict(model.named_parameters())[key].grad
        if g is None or g.norm().item() == 0:
            grads_ok = False
            print('  zero/missing grad:', key)
    _check('key weights have non-zero grad', grads_ok)


def test_checkpoint_roundtrip(device):
    from elastic import SubnetConfig, apply_elastic, full_config, set_subnet

    model = _build(device)
    apply_elastic(model)
    model.eval()
    x = torch.randn(1, 3, 256, 256, device=device)
    sc = SubnetConfig((0.5,) * 4, 0.5, 0.5, 0.5, 'floor', 'half')

    def logits(m, cfg):
        set_subnet(cfg)
        with torch.no_grad():
            return m.decode_head.forward(m.backbone(x))

    full_before = logits(model, full_config())
    half_before = logits(model, sc)
    sd = model.state_dict()

    model2 = _build(device)
    apply_elastic(model2)
    model2.load_state_dict(sd, strict=True)
    model2.eval()
    full_after = logits(model2, full_config())
    half_after = logits(model2, sc)
    _check('checkpoint roundtrip full',
           (full_before - full_after).abs().max().item() < 1e-6)
    _check('checkpoint roundtrip half',
           (half_before - half_after).abs().max().item() < 1e-6)


def test_sampler_determinism():
    from elastic.subnets import sample_configs

    base = dict(seed=42, widths=[0.25, 0.5, 0.75, 1.0], w_min=0.25,
                num_sample=4, prog_iters=100, matformer_scales=[0.125, 0.25,
                                                               0.5, 1.0],
                fjord_p=[0.2, 0.4, 0.6, 0.8, 1.0])
    for method in ('snn', 'usnet', 'ofa', 'matformer', 'fjord', 'dod'):
        ecfg = dict(base, method=method)
        a = [c.key() for c in sample_configs(ecfg, 7)]
        b = [c.key() for c in sample_configs(ecfg, 7)]
        _check(f'{method} sampler deterministic', a == b)
    ecfg = dict(base, method='usnet')
    keys = {tuple(c.key() for c in sample_configs(ecfg, it))
            for it in range(10)}
    _check('usnet sampler varies across iters', len(keys) > 1)


def test_eval_grids(device):
    from elastic import apply_elastic, set_subnet
    from elastic.profile import active_params
    from elastic.subnets import eval_grid

    model = _build(device)
    apply_elastic(model)
    model.eval()
    x = torch.randn(1, 3, 256, 256, device=device)
    base = dict(seed=42, widths=[0.25, 0.5, 0.75, 1.0], w_min=0.25,
                num_sample=4, matformer_scales=[0.125, 0.25, 0.5, 1.0],
                fjord_p=[0.2, 0.4, 0.6, 0.8, 1.0])
    for method in ('snn', 'usnet', 'ofa', 'matformer', 'fjord', 'dod'):
        grid = eval_grid(method, dict(base, method=method))
        params = []
        with torch.no_grad():
            for sc in grid:
                set_subnet(sc)
                feats = model.backbone(x)
                logits = model.decode_head.forward(feats)
                assert tuple(logits.shape) == (1, 150, 64, 64)
                params.append(active_params(model)[0])
        _check(f'{method} grid params decrease', min(params) < max(params))


def test_dod(device):
    from elastic import SubnetConfig, apply_elastic, full_config, set_subnet
    from elastic.context import width_of
    from elastic.subnets import dod_config, dod_subnet

    ecfg = dict(method='dod', kernel_ratio=0.125, head_dim=32,
                dod_decoder=True, seed=42)
    model = _build(device)
    apply_elastic(model)
    model.eval()
    x = torch.randn(1, 3, 256, 256, device=device)
    with torch.no_grad():
        set_subnet(full_config())
        full = model.decode_head.forward(model.backbone(x))
        set_subnet(dod_subnet(ecfg, 32))
        t1 = model.decode_head.forward(model.backbone(x))
        _check('dod w=full equals full width',
               (full - t1).abs().max().item() < 1e-6)
        mins = dod_subnet(ecfg, 4)
        hw = width_of(32, mins.head_mult, mins.round_mode)
        _check('dod min head width == core', hw == 4, str(hw))
        feats = model.backbone(x)
        logits = model.decode_head.forward(feats)
        _check('dod min logits shape', tuple(logits.shape) == (1, 150, 64, 64))

    # deterministic sampling and width range
    _check('dod sampling deterministic',
           [c.key() for c in [dod_config(ecfg, 3)]] ==
           [c.key() for c in [dod_config(ecfg, 3)]])
    ok = all(0.125 - 1e-12 <= dod_subnet(ecfg, w).mlp_mult <= 1.0
             for w in range(4, 33))
    _check('dod ffn ratio range', ok)

    # attn scale: identical at full width, different at reduced width
    set_subnet(SubnetConfig((1,) * 4, 1.0, 1.0, 1.0, 'round',
                            attn_scale='orig'))
    with torch.no_grad():
        o1 = model.decode_head.forward(model.backbone(x))
    set_subnet(SubnetConfig((1,) * 4, 1.0, 1.0, 1.0, 'round',
                            attn_scale='rescale'))
    with torch.no_grad():
        r1 = model.decode_head.forward(model.backbone(x))
    _check('attn_scale identical at full width',
           (o1 - r1).abs().max().item() < 1e-6)
    set_subnet(SubnetConfig((1,) * 4, 1.0, 0.5, 1.0, 'round',
                            attn_scale='orig'))
    with torch.no_grad():
        o2 = model.decode_head.forward(model.backbone(x))
    set_subnet(SubnetConfig((1,) * 4, 1.0, 0.5, 1.0, 'round',
                            attn_scale='rescale'))
    with torch.no_grad():
        r2 = model.decode_head.forward(model.backbone(x))
    _check('attn_scale differs at reduced width',
           (o2 - r2).abs().max().item() > 1e-4)
    set_subnet(full_config())


def test_order_init_rank_exact(device):
    from elastic.order_init import InitConfig, SwinOrderInit

    model = _build(device)
    torch.manual_seed(0)
    calib = [torch.randn(2, 3, 512, 512, device=device) for _ in range(2)]
    heldout = [torch.randn(1, 3, 512, 512, device=device) for _ in range(1)]
    init = SwinOrderInit(model, InitConfig(device=str(device)))
    before = init.drift(heldout)
    init.rank(calib)
    after = init.drift(heldout)
    # relative NMSE: GPU TF32 convolutions make absolute logit differences
    # ~1e-3 even for a mathematically exact change of basis.
    _check('dod rank preserves full-width logits',
           after['logits_nmse'] < 1e-5,
           f"nmse={after['logits_nmse']:.2e} "
           f"max_abs={after['logits_max_abs']:.2e}")


def test_decoder_nesting(device):
    import random
    from elastic import apply_elastic, full_config, set_subnet
    from elastic.profile import active_params
    from elastic.subnets import dod_subnet, matformer_configs, ofa_configs
    from elastic.order_init import InitConfig, SwinOrderInit

    ecfg = dict(method='dod', kernel_ratio=0.125, head_dim=32,
                dod_decoder=True, seed=42)
    sc = dod_subnet(ecfg, 4)
    _check('dod decoder follows width ratio',
           abs(sc.decoder_mult - 4 / 32) < 1e-12)
    ms = matformer_configs([0.125, 1.0], random.Random(0))[0]
    _check('matformer decoder follows scale',
           abs(ms.decoder_mult - ms.mlp_mult) < 1e-12)
    ofa = ofa_configs([0.25, 1.0], 0.25, 2, random.Random(0))
    _check('ofa carries a decoder width',
           any(c.decoder_mult < 1.0 for c in ofa))

    model = _build(device)
    apply_elastic(model)
    model.eval()
    set_subnet(full_config())
    p_full = active_params(model)[0]
    x = torch.randn(1, 3, 256, 256, device=device)
    set_subnet(sc)
    with torch.no_grad():
        feats = model.backbone(x)
        out = model.decode_head.forward(feats)
        aux = model.auxiliary_head.forward(feats)
    p_min = active_params(model)[0]
    _check('decoder min logits shape', tuple(out.shape) == (1, 150, 64, 64))
    _check('decoder min reduces params', p_min < p_full, f'{p_min} < {p_full}')
    set_subnet(full_config())

    # decoder rank must preserve the full-width function exactly
    base = _build(device)
    init = SwinOrderInit(base, InitConfig(device=str(device)))
    xt = torch.randn(1, 3, 512, 512, device=device)
    with torch.no_grad():
        ft = init.teacher.backbone(xt)
        ref_dec = init.teacher.decode_head.forward(ft)
        ref_aux = init.teacher.auxiliary_head.forward(ft)
        init.decoder_rank([torch.randn(2, 3, 512, 512, device=device)])
        fs = init.model.backbone(xt)
        dec = init.model.decode_head.forward(fs)
        auxo = init.model.auxiliary_head.forward(fs)
    nm = float(((dec - ref_dec) ** 2).mean() / (ref_dec ** 2).mean())
    nma = float(((auxo - ref_aux) ** 2).mean() / (ref_aux ** 2).mean())
    _check('decoder rank preserves decode logits', nm < 1e-5, f'nmse={nm:.2e}')
    _check('decoder rank preserves aux logits', nma < 1e-5, f'nmse={nma:.2e}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    device = torch.device(args.device)
    test_sampler_determinism()
    test_full_width_equivalence(device)
    test_subnet_shapes_and_params(device)
    test_gradient_coverage(device)
    test_checkpoint_roundtrip(device)
    test_eval_grids(device)
    test_dod(device)
    test_order_init_rank_exact(device)
    test_decoder_nesting(device)
    print('ALL TESTS PASSED')


if __name__ == '__main__':
    main()
