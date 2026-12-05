"""Evaluate the nested prefix subnetworks of a DOD checkpoint.

The DOD ViT only takes the reduced-width path in ``train()`` mode: it slices the
qkv/proj rows and MLP hidden channels according to the active head width. Its
forward normally samples a new width on every call, so we monkey-patch
``generate_mask`` to a no-op and set a fixed active width ``h``. Dropout and
drop-path are disabled and the model runs under ``no_grad``.

The script sweeps a list of per-head widths ``h`` and writes, for each one, the
active parameter count, MACs and validation accuracy to a JSON file.
"""

import argparse
import json
import os

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, SequentialSampler
from torch.utils.flop_counter import FlopCounterMode
from torchvision.datasets import ImageFolder
from timm.utils import accuracy

from datasets import build_transform
from models_dod import create_model


def set_width(model, h):
    """Keep the first ``h`` dims of every head; MLP keeps the matching 4x block."""
    heads = model.num_heads
    for blk in model.blocks:
        blk.attn.head_mask_point = h
        blk.attn.head_index = None
        blk.mlp.mlp_mask_point = h * heads * 4
        blk.mlp.mlp_index = None


def measure_macs(model, h, device):
    set_width(model, h)
    x = torch.randn(2, 3, 224, 224, device=device)
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        model(x)
    return counter.get_total_flops() / 2 / x.shape[0]


@torch.no_grad()
def evaluate(loader, model, device):
    correct1 = correct5 = total = 0
    for images, target in loader:
        images = images.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)
        out = model(images)
        acc1, acc5 = accuracy(out, target, topk=(1, 5))
        correct1 += acc1.item() * images.size(0) / 100.0
        correct5 += acc5.item() * images.size(0) / 100.0
        total += images.size(0)
    return 100.0 * correct1 / total, 100.0 * correct5 / total


def active_params(model, h):
    heads = model.num_heads
    c = model.embed_dim
    hidden = h * heads * 4
    total = c * 3 * 16 * 16 + c            # patch embed
    total += c * 197 + c                   # pos + cls
    for _ in range(len(model.blocks)):
        total += 4 * c                     # two LayerNorms
        total += 3 * heads * h * c + 3 * heads * h  # qkv
        total += c * heads * h + c         # proj
        total += hidden * c + hidden       # fc1
        total += c * hidden + c            # fc2
    total += 2 * c                         # final norm
    total += 1000 * c + 1000               # head
    return int(total)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--model", default="vit_base", choices=["vit_base", "vit_small", "vit_tiny"])
    p.add_argument("--kernel-ratio", type=float, default=0.25,
                   help="core ratio used during training")
    p.add_argument("--data-path", default="", help="ImageNet root with val/")
    p.add_argument("--out", default="dod_subnets.json")
    p.add_argument("--batch-size", default=256, type=int)
    p.add_argument("--workers", default=16, type=int)
    p.add_argument("--device", default="cuda")
    p.add_argument("--hs", default="",
                   help="comma-separated per-head widths; empty = all integer widths "
                        "from kernel_ratio*head_dim to head_dim")
    p.add_argument("--input-size", default=224, type=int)
    p.add_argument("--eval-crop-ratio", default=0.875, type=float)
    args = p.parse_args()

    device = torch.device(args.device)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    model = create_model(args.model, pretrained=False, num_classes=1000,
                         kernel_ratio=args.kernel_ratio)
    model.load_state_dict(ck["model"])
    model.to(device)
    model.train()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
        if hasattr(m, "drop_prob"):
            m.drop_prob = 0.0
    model.generate_mask = lambda progress=1.0: None

    dataset = ImageFolder(os.path.join(args.data_path, "val"),
                          build_transform(is_train=False, args=args))
    loader = DataLoader(dataset, batch_size=args.batch_size,
                        sampler=SequentialSampler(dataset),
                        num_workers=args.workers, pin_memory=True)

    head_dim = model.embed_dim // model.num_heads
    if args.hs:
        hs = [int(x) for x in args.hs.split(",")]
    else:
        lo = max(1, int(round(head_dim * args.kernel_ratio)))
        hs = list(range(lo, head_dim + 1))

    full_macs = measure_macs(model, head_dim, device)
    results = []
    for h in hs:
        set_width(model, h)
        macs = measure_macs(model, h, device)
        acc1, acc5 = evaluate(loader, model, device)
        row = {
            "method": "dod",
            "label": f"dod_h{h}",
            "head_width": h,
            "head_dim": head_dim,
            "width_ratio": h / head_dim,
            "macs": macs,
            "macs_pct": 100.0 * macs / full_macs,
            "params": active_params(model, h),
            "acc1": acc1,
            "acc5": acc5,
            "ckpt_epoch": ck.get("epoch"),
        }
        results.append(row)
        print(f"[dod] h={h:2d} MACs={macs / 1e9:6.2f}G "
              f"({100.0 * macs / full_macs:5.1f}%) acc1={acc1:.2f} acc5={acc5:.2f}",
              flush=True)
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
