import argparse
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)
sys.path.insert(0, os.path.join(_ROOT, 'tools'))

import mmseg  # noqa: F401,E402
from mmengine.config import Config, DictAction  # noqa: E402
from mmengine.runner import Runner  # noqa: E402

import fast_loss  # noqa: E402
from elastic import apply_elastic  # noqa: E402
from elastic.loops import (ElasticIterHook, FullWidthHook,  # noqa: E402
                           install_elastic_train_step)
from resume_utils import resume_from_last  # noqa: E402


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    parser.add_argument('--work-dir', default=None)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--cfg-options', nargs='+', action=DictAction)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = Config.fromfile(args.config)
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    if args.cfg_options is not None:
        cfg.merge_from_dict(args.cfg_options)
    cfg.resume = False

    if os.environ.get('FAST_SEG', '1') == '1':
        fast_loss.install(acc_every=10)

    runner = Runner.from_cfg(cfg)
    preloaded = False
    if args.resume and resume_from_last(runner, cfg.work_dir, cfg.param_scheduler):
        print(f'[resume] continued from {cfg.work_dir}/last_checkpoint')
        preloaded = True
    elif cfg.get('load_from'):
        # load load_from before patching so per-width BN slots copy the
        # pretrained statistics; train() then skips its own init/load
        runner.load_or_resume()
        preloaded = True
    model = runner.model
    meta = apply_elastic(model, cfg.get('elastic', {}))
    if preloaded:
        model._is_init = True
    ecfg = install_elastic_train_step(
        model, cfg.get('elastic', {}), max_iters=cfg.train_cfg.max_iters)
    print(f'[elastic] method={ecfg["method"]} max_iters={cfg.train_cfg.max_iters} '
          f'val_interval={cfg.train_cfg.val_interval} blocks='
          f'{meta["backbone"]["num_blocks"]}')

    runner.register_hook(ElasticIterHook(), priority='NORMAL')
    runner.register_hook(FullWidthHook(), priority='HIGH')
    runner.train()


if __name__ == '__main__':
    main()
