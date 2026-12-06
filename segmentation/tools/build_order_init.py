"""Build the variance-sorted prefix initialization for DOD-Swin.

Order-only (permutation) stage: MLP hidden units, attention QK/VO channels and
UPerNet decoder channels are reordered by activation variance; the full-width
function is unchanged.  The resulting checkpoint is what the ``configs/elastic``
runs load via ``load_from``.

    python tools/build_order_init.py --config configs/elastic/dod.py \
        --out pretrain/order_init.pth --crops 96 --heldout 16
"""
import argparse
import json
import os
import random
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _ROOT)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import mmseg  # noqa: F401,E402
from mmengine.config import Config  # noqa: E402
from mmengine.registry import init_default_scope  # noqa: E402

from elastic.order_init import InitConfig, SwinOrderInit  # noqa: E402

MEAN = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1)
STD = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1)


def load_crops(img_dir, n, size=512, seed=42):
    files = sorted(f for f in os.listdir(img_dir) if f.endswith('.jpg'))
    rng = random.Random(seed)
    picks = rng.sample(files, min(n, len(files)))
    crops = []
    for f in picks:
        im = cv2.imread(os.path.join(img_dir, f), cv2.IMREAD_COLOR)
        h, w = im.shape[:2]
        s = size / min(h, w)
        if abs(s - 1.0) > 1e-6:
            im = cv2.resize(im, (max(size, int(round(w * s))),
                                 max(size, int(round(h * s)))),
                            interpolation=cv2.INTER_LINEAR)
        H, W = im.shape[:2]
        y = rng.randrange(0, H - size + 1)
        x = rng.randrange(0, W - size + 1)
        im = im[y:y + size, x:x + size][:, :, ::-1]
        t = torch.from_numpy(np.ascontiguousarray(im)).float().permute(2, 0, 1)
        crops.append((t - MEAN) / STD)
    return crops


def to_batches(crops, bs):
    return [torch.stack(crops[i:i + bs]) for i in range(0, len(crops), bs)]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/elastic/dod.py')
    parser.add_argument('--out', default='pretrain/order_init.pth')
    parser.add_argument('--crops', type=int, default=96)
    parser.add_argument('--heldout', type=int, default=16)
    parser.add_argument('--batch-size', type=int, default=2)
    parser.add_argument('--no-attn', action='store_true')
    parser.add_argument('--no-mlp', action='store_true')
    parser.add_argument('--no-decoder', action='store_true')
    parser.add_argument('--no-dec-rank', action='store_true')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    init_default_scope('mmseg')
    from mmengine.registry import MODELS
    model = MODELS.build(cfg.model)
    # MODELS.build does not run init_cfg; the Runner normally calls this.
    model.init_weights()
    pretrain_path = os.environ.get('SWIN_PRETRAIN',
                                   'pretrain/swin_tiny_patch4_window7_224.pth')
    pre = torch.load(pretrain_path, map_location='cpu')
    w = model.backbone.state_dict()['patch_embed.projection.weight'].cpu()
    print('pretrained check |w-pre| =', float((w - pre['patch_embed.projection.weight']).abs().max()))

    data_root = cfg.train_dataloader.dataset.data_root
    img_dir = os.path.join(data_root, 'images/training')
    crops = load_crops(img_dir, args.crops + args.heldout, seed=args.seed)
    calib = to_batches(crops[:args.crops], args.batch_size)
    heldout = to_batches(crops[args.crops:], 1)

    icfg = InitConfig(
        do_attn=not args.no_attn, do_mlp=not args.no_mlp,
        do_decoder=not args.no_decoder, do_dec_rank=not args.no_dec_rank,
        batch_size=args.batch_size, device=args.device)
    init = SwinOrderInit(model, icfg)
    model, log = init.run(calib, heldout)

    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    torch.save(model.state_dict(), args.out)
    log_path = os.path.splitext(args.out)[0] + '_log.json'
    with open(log_path, 'w') as f:
        json.dump(log, f, indent=2)
    print('saved', args.out)
    print('drift_after_rank ', json.dumps(log['drift_after_rank']))


if __name__ == '__main__':
    main()
