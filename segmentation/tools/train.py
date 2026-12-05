import argparse
import os
import sys

import mmseg  # noqa: F401  registers mmseg datasets/models/loops
from mmengine.config import Config, DictAction
from mmengine.runner import Runner

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_loss  # noqa: E402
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
    if args.resume and resume_from_last(runner, cfg.work_dir, cfg.param_scheduler):
        print(f'[resume] continued from {cfg.work_dir}/last_checkpoint')
    runner.train()


if __name__ == '__main__':
    main()
