"""Standalone retrieval evaluation: zero-shot, checkpoint, width sweep."""

from __future__ import annotations

import argparse
import json
import os

import torch

from .data import load_index
from .model import build_model, load_model_state, patch_model, set_fixed_width
from .retrieval import build_eval_loaders, evaluate_loaders
from .utils import seed_all, setup_offline


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=os.environ.get("CLIP_DOD_DATA_ROOT", "data/flickr30k"))
    p.add_argument("--weights", default=os.environ.get("CLIP_DOD_WEIGHTS", "checkpoints/ViT-B-16.pt"))
    p.add_argument("--method", choices=["baseline", "dod"], default="baseline")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--widths", default="64")
    p.add_argument("--posthoc-dod", action="store_true",
                   help="patch a baseline checkpoint with DOD slicing before sweeping")
    p.add_argument("--kernel-ratio", type=float, default=0.25)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output", required=True)
    p.add_argument("--limit", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    setup_offline()
    seed_all(args.seed)

    from open_clip import get_tokenizer

    tokenizer = get_tokenizer("ViT-B-16")
    items = load_index(args.data_root)[args.split]
    if args.limit:
        items = items[: args.limit]
    image_root = os.path.join(args.data_root, "images")

    model = build_model(
        args.method, args.weights, device=args.device, kernel_ratio=args.kernel_ratio, seed=args.seed
    )
    if args.checkpoint:
        ckpt = torch.load(args.checkpoint, map_location="cpu")
        state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
        load_model_state(model, state)
    if args.posthoc_dod and args.method == "baseline":
        model = patch_model(model, kernel_ratio=args.kernel_ratio, seed=args.seed).to(args.device)

    image_loader, text_loader = build_eval_loaders(
        items, image_root, batch_size=args.batch_size, workers=args.workers
    )

    widths = [int(x) for x in args.widths.split(",") if x.strip()]
    results = []
    for width in widths:
        if args.method == "dod" or args.posthoc_dod:
            set_fixed_width(model, width)
        metrics = evaluate_loaders(
            model, image_loader, text_loader, tokenizer, args.device,
            width=width if (args.method == "dod" or args.posthoc_dod) else None,
        )
        results.append({"width": width, **metrics})
        print(f"[{args.split} w={width}] rsum={metrics['rsum']:.2f} "
              f"i2t={metrics['i2t_r1']:.2f}/{metrics['i2t_r5']:.2f}/{metrics['i2t_r10']:.2f} "
              f"t2i={metrics['t2i_r1']:.2f}/{metrics['t2i_r5']:.2f}/{metrics['t2i_r10']:.2f}")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as f:
        json.dump({"args": vars(args), "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
