"""Compute-matched iteration counts for the five elastic methods.

Baseline reference: 20,000 iterations of the plain model.  Each method's
per-iteration training FLOPs (students fwd+bwd ~3x forward + no-grad teacher)
is measured with torch's FlopCounterMode at 512x512, and the iteration count is
scaled so that total training compute matches the baseline.
"""
import argparse
import json
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import mmseg  # noqa: F401,E402
from mmengine.config import Config  # noqa: E402
from mmengine.registry import init_default_scope  # noqa: E402

from elastic import apply_elastic, set_subnet, full_config  # noqa: E402
from elastic.profile import method_cost, sweep  # noqa: E402

METHODS = ['dod', 'snn', 'usnet', 'ofa', 'matformer', 'fjord']


def build(config_path):
    from mmengine.registry import MODELS
    init_default_scope('mmseg')
    cfg = Config.fromfile(config_path)
    model = MODELS.build(cfg.model)
    apply_elastic(model, dict(cfg.get('elastic', {})))
    model.eval()
    return cfg, model


def round_iters(n, step=500):
    return max(step, int(n // step) * step)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config-dir', default='configs/elastic')
    parser.add_argument('--methods', nargs='+', default=METHODS)
    parser.add_argument('--baseline-iters', type=int, default=20000)
    parser.add_argument('--out', default='work_dirs/elastic_profile.json')
    args = parser.parse_args()

    results = {}
    for method in args.methods:
        path = os.path.join(args.config_dir, f'{method}.py')
        cfg, model = build(path)
        ecfg = dict(cfg.elastic)
        cur = cfg.train_cfg.max_iters
        cost = method_cost(model, ecfg, cur)
        iters = round_iters(cost['matched_iters'])
        results[method] = {
            **cost,
            'cfg_max_iters': cur,
            'suggested_iters': iters,
            'flops_per_iter_e12': cost['step_flops'] / 1e12,
        }
        print(f'[{method}] cost={cost["cost_vs_baseline"]:.3f}x baseline, '
              f'step={cost["step_flops"] / 1e12:.2f} TFLOPs, '
              f'matched_iters={cost["matched_iters"]} -> {iters}')

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print('wrote', args.out)


if __name__ == '__main__':
    main()
