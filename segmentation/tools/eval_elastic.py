"""Evaluate every subnet of an elastic checkpoint and dump a JSON report.

    python tools/eval_elastic.py CONFIG CHECKPOINT --work-dir DIR
"""
import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import torch  # noqa: E402
import mmseg  # noqa: F401,E402
from mmengine.config import Config, DictAction  # noqa: E402
from mmengine.runner import Runner  # noqa: E402

from elastic import apply_elastic, full_config, set_subnet  # noqa: E402
from elastic.context import width_of  # noqa: E402
from elastic.profile import forward_flops, active_params  # noqa: E402
from elastic.subnets import eval_grid, extra_grid  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('checkpoint')
    parser.add_argument('--work-dir', default=None)
    parser.add_argument('--out', default=None)
    parser.add_argument('--append', action='store_true',
                        help='keep subnets already present in the output JSON')
    parser.add_argument('--recal-batches', type=int, default=0,
                        help='BN-recalibrate untrained probe subnets on N '
                             'val batches before evaluating them')
    parser.add_argument('--recal-all', action='store_true',
                        help='recalibrate every subnet (official US-Net '
                             'protocol calibrates BN at the test width)')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def bn_state(model):
    state = []
    for m in model.modules():
        if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
            state.append((m, m.running_mean.clone(), m.running_var.clone(),
                          m.num_batches_tracked.clone()
                          if m.num_batches_tracked is not None else None))
    return state


def recalibrate(model, batches):
    """Overwrite BN running stats at the active subnet, then restore them.

    Discrete-width methods (SNN/OFA/FjORD) train each width with its own BN
    statistics; unseen widths reuse mismatched stats and collapse without this.
    """
    saved = bn_state(model)
    model.train()
    with torch.no_grad():
        for batch in batches:
            data = model.data_preprocessor(batch, True)
            feats = model.extract_feat(data['inputs'])
            model.decode_head.forward(feats)
            if model.with_auxiliary_head:
                model.auxiliary_head.forward(feats)
    model.eval()
    return saved


def restore_bn(saved):
    for m, rm, rv, nbt in saved:
        m.running_mean.copy_(rm)
        m.running_var.copy_(rv)
        if nbt is not None:
            m.num_batches_tracked.copy_(nbt)


def evaluate_cfg(runner, evaluator, cfg):
    set_subnet(cfg)
    evaluator.dataset_meta = runner.val_dataloader.dataset.metainfo
    model = runner.model
    model.eval()
    with torch.no_grad():
        for batch in runner.val_dataloader:
            outputs = model.val_step(batch)
            evaluator.process(data_samples=outputs, data_batch=batch)
    metrics = evaluator.evaluate(len(runner.val_dataloader.dataset))
    inner = evaluator.metrics
    inner = inner.values() if isinstance(inner, dict) else inner
    for metric in inner:
        if hasattr(metric, 'reset'):
            metric.reset()
        else:
            metric.results.clear()  # mmseg metrics store a plain list
    return metrics


def main():
    args = parse_args()
    config = Config.fromfile(args.config)
    if args.work_dir is not None:
        config.work_dir = args.work_dir
    config.load_from = args.checkpoint
    if args.cfg_options is not None:
        config.merge_from_dict(args.cfg_options)

    runner = Runner.from_cfg(config)
    model = runner.model
    # patch before loading so per-width BN slots are part of the state dict
    apply_elastic(model, dict(config.get('elastic', {})))
    # Runner.from_cfg only builds the graph; loading happens in train/val/test
    runner.load_or_resume()
    model.eval()

    ecfg = dict(config.get('elastic', {}))
    method = ecfg.get('method', 'snn')
    grid = [(sc, True) for sc in eval_grid(method, ecfg)]
    seen = {sc.key() for sc, _ in grid}
    # DOD / US-Net train dense width families, so their probes are trained
    # subnets too (filled markers); the discrete-width methods' probes are
    # genuinely untrained (hollow markers).
    dense = method in ('dod', 'usnet')
    grid += [(sc, dense) for sc in extra_grid(method, ecfg)
             if sc.key() not in seen]
    evaluator = runner.val_evaluator

    out = args.out or os.path.join(
        args.work_dir or config.work_dir, 'eval_subnets.json')
    results = {}
    if args.append and os.path.isfile(out):
        results = json.load(open(out))['results']
        for row in results.values():
            row.setdefault('trained', True)
    done = set(results)

    recal_loader = None
    if args.recal_batches > 0:
        from mmengine.dataset import pseudo_collate
        recal_loader = torch.utils.data.DataLoader(
            runner.val_dataloader.dataset, batch_size=8, shuffle=True,
            num_workers=4, collate_fn=pseudo_collate)

    for sc, trained in grid:
        key = sc.key()
        if key in done:
            stale_probe = (args.recal_batches > 0 and not trained
                           and results[key].get('recal_batches', 0) == 0)
            if not stale_probe:
                continue
        set_subnet(sc)
        flops = forward_flops(model, (512, 512))
        params, buffers = active_params(model)
        saved, recal_batches = None, 0
        if recal_loader is not None and (not trained or args.recal_all):
            import itertools
            saved = recalibrate(model, itertools.islice(
                recal_loader, args.recal_batches))
            recal_batches = args.recal_batches
        metrics = evaluate_cfg(runner, evaluator, sc)
        if saved is not None:
            restore_bn(saved)
            set_subnet(sc)
        row = {
            **sc.as_dict(),
            'active_params': int(params + buffers),
            'flops': float(flops),
            'macs_g': float(flops) / 2e9,
            'miou': float(metrics['mIoU']),
            'macc': float(metrics['mAcc']),
            'aacc': float(metrics['aAcc']),
            'trained': bool(trained),
            'recal_batches': recal_batches,
        }
        if method == 'dod':
            head_dim = int(ecfg.get('head_dim', 32))
            hw = width_of(head_dim, sc.head_mult, sc.round_mode)
            row.update({'head_width': hw, 'width_ratio': hw / head_dim})
        results[key] = row
        print(f'[subnet] {sc.label:<14s} mIoU={metrics["mIoU"]:.2f} '
              f'mAcc={metrics["mAcc"]:.2f} params={(params + buffers) / 1e6:.1f}M '
              f'macs={flops / 2e9:.0f}G{" (untrained)" if not trained else ""}')
        set_subnet(full_config())

    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump({'method': method, 'checkpoint': args.checkpoint,
                   'results': results}, f, indent=2)
    print('wrote', out)


if __name__ == '__main__':
    main()
