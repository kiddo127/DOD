"""Fine-tune OpenCLIP ViT-B/16 on Karpathy image-text retrieval.

Supports plain full-width fine-tuning and DOD fine-tuning with one global
per-head truncation point shared by both towers.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
from torch.utils.data import DataLoader

from .data import TrainDataset, build_train_transform, load_index
from .model import (
    build_model,
    checkpoint_meta,
    load_model_state,
    save_checkpoint,
    set_fixed_width,
    write_meta,
)
from .retrieval import build_eval_loaders, evaluate_loaders
from .utils import JsonlLogger, seed_all, setup_offline


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", default=os.environ.get("CLIP_DOD_DATA_ROOT", "data/flickr30k"))
    p.add_argument("--weights", default=os.environ.get("CLIP_DOD_WEIGHTS", "checkpoints/ViT-B-16.pt"))
    p.add_argument("--init-state", default=None,
                   help="state_dict checkpoint applied before DOD training; by default "
                        "auto-detected from outs/nested_init/<dataset>/sorted_state.pt")
    p.add_argument("--no-init-state", action="store_true",
                   help="disable the default sorted-nested initialization")
    p.add_argument("--method", choices=["baseline", "dod"], default="baseline")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--kernel-ratio", type=float, default=0.125,
                   help="DOD core ratio; per-head width is uniform in [core, 64]")
    p.add_argument("--anchor-every", type=int, default=0,
                   help="force the full-width subnet every K steps (0 = none)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--eval-workers", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--resume", default=None, help="path to last.pt/best.pt to continue from")
    p.add_argument("--limit-train", type=int, default=None)
    p.add_argument("--limit-val", type=int, default=None)
    p.add_argument("--log-every", type=int, default=23)
    p.add_argument("--zero-shot-first", action="store_true")
    p.add_argument("--sweep-widths", default="8,16,24,32,40,48,56,64")
    args = p.parse_args()
    return args


def make_optimizer(model, lr: float, wd: float):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "ln_" in name or "logit_scale" in name:
            no_decay.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": wd},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )


def make_scheduler(optimizer, total_steps: int, warmup_frac: float):
    warmup = max(1, int(total_steps * warmup_frac))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return step / warmup
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def main():
    args = parse_args()
    if args.method == "dod" and args.init_state is None and not args.no_init_state:
        cand = os.path.join("outs", "nested_init",
                            os.path.basename(os.path.normpath(args.data_root)),
                            "sorted_state.pt")
        if os.path.isfile(cand):
            args.init_state = cand
            print(f"[init-state] auto-detected sorted init: {cand}")
    setup_offline()
    seed_all(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    from open_clip import get_tokenizer
    from open_clip.loss import ClipLoss

    tokenizer = get_tokenizer("ViT-B-16")
    index = load_index(args.data_root)
    train_items = index["train"][: args.limit_train] if args.limit_train else index["train"]
    val_items = index["val"][: args.limit_val] if args.limit_val else index["val"]
    test_items = index["test"][: args.limit_val] if args.limit_val else index["test"]
    image_root = os.path.join(args.data_root, "images")
    print(f"[data] train={len(train_items)} val={len(val_items)} test={len(test_items)}")

    model = build_model(
        args.method,
        args.weights,
        device=args.device,
        kernel_ratio=args.kernel_ratio,
        seed=args.seed,
    )
    if args.init_state:
        ckpt = torch.load(args.init_state, map_location="cpu")
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        load_model_state(model, state)
        print(f"[init-state] loaded {args.init_state}")
    model.train()
    criterion = ClipLoss()
    optimizer = make_optimizer(model, args.lr, args.wd)
    train_tf = build_train_transform()
    train_ds = TrainDataset(train_items, image_root, train_tf, seed=args.seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=len(train_ds) >= args.batch_size,
        num_workers=args.workers,
        pin_memory=True,
        # workers must be recreated each epoch so set_epoch() reaches the
        # dataset copy that picks the per-epoch caption
        persistent_workers=False,
        prefetch_factor=4 if args.workers > 0 else None,
    )
    steps_per_epoch = max(1, len(train_loader) // args.grad_accum)
    total_steps = args.epochs * steps_per_epoch
    if args.max_steps:
        total_steps = min(total_steps, args.max_steps)
    scheduler = make_scheduler(optimizer, total_steps, args.warmup_frac)

    start_epoch = 0
    global_step = 0
    best_rsum = -1.0
    history = []
    if args.resume:
        ckpt = torch.load(args.resume, map_location="cpu")
        load_model_state(model, ckpt["model"])
        if ckpt.get("optimizer") is not None:
            optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scheduler") is not None:
            scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt.get("epoch", -1)) + 1
        global_step = int(ckpt.get("global_step", 0))
        best_rsum = float(ckpt.get("best_rsum", ckpt.get("val", {}).get("rsum", -1.0)))
        history = ckpt.get("history", [])
        if not history:
            prev_path = os.path.join(args.output_dir, "summary.json")
            if os.path.exists(prev_path):
                with open(prev_path) as f:
                    prev = json.load(f)
                history = prev.get("history", [])
                if best_rsum < 0:
                    best_rsum = float(prev.get("best_val_rsum", -1.0))
        if args.method == "dod" and ckpt.get("dod_schedule_idx") is not None:
            model.dod_width._build_schedule()
            model.dod_width._schedule_idx = int(ckpt["dod_schedule_idx"])
        if ckpt.get("rng_state") is not None:
            torch.set_rng_state(ckpt["rng_state"])
        if ckpt.get("cuda_rng_state") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(ckpt["cuda_rng_state"])
        print(f"[resume] {args.resume} -> epoch {start_epoch}, step {global_step}, "
              f"best_rsum {best_rsum:.2f}", flush=True)

    val_image_loader, val_text_loader = build_eval_loaders(
        val_items, image_root, batch_size=args.eval_batch_size, workers=args.eval_workers
    )
    test_image_loader, test_text_loader = build_eval_loaders(
        test_items, image_root, batch_size=args.eval_batch_size, workers=args.eval_workers
    )

    logger = JsonlLogger(os.path.join(args.output_dir, "metrics.jsonl"))
    meta = checkpoint_meta(
        model, args.method,
        data=os.path.basename(os.path.normpath(args.data_root)),
        batch_size=args.batch_size, lr=args.lr,
        anchor_every=args.anchor_every, seed=args.seed,
        init_state=args.init_state,
    )
    write_meta(os.path.join(args.output_dir, "dod_config.json"), meta)
    print(f"[meta] {json.dumps(meta)}")

    if args.zero_shot_first:
        zs = evaluate_loaders(model, test_image_loader, test_text_loader, tokenizer, args.device)
        print(f"[zero-shot] {json.dumps(zs)}")
        logger.log(event="zero_shot", **zs)

    stop = False
    for epoch in range(start_epoch, args.epochs):
        train_ds.set_epoch(epoch)
        epoch_loss = 0.0
        epoch_steps = 0
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        for micro, (images, captions) in enumerate(train_loader):
            is_anchor = args.method == "dod" and args.anchor_every > 0 and (
                global_step % args.anchor_every == 0)
            if args.method == "dod":
                model.dod_width.force_full = is_anchor
            images = images.to(args.device, non_blocking=True)
            tokens = tokenizer(list(captions)).to(args.device)
            image_f, text_f, logit_scale = model(images, tokens)
            loss = criterion(image_f, text_f, logit_scale) / args.grad_accum
            loss.backward()

            if (micro + 1) % args.grad_accum != 0:
                continue
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            width = (
                model.dod_width.head_width
                if args.method == "dod"
                else model.visual.transformer.resblocks[0].attn.head_dim
            )
            epoch_loss += loss.item() * args.grad_accum
            epoch_steps += 1
            if global_step % args.log_every == 0:
                logger.log(
                    event="step", epoch=epoch, step=global_step, loss=loss.item() * args.grad_accum,
                    lr=scheduler.get_last_lr()[0], width=width, anchor=bool(is_anchor),
                    grad_norm=float(grad_norm), logit_scale=float(logit_scale),
                )
            global_step += 1
            if args.max_steps and global_step >= args.max_steps:
                stop = True
                break
        train_sec = time.time() - t0

        val = evaluate_loaders(model, val_image_loader, val_text_loader, tokenizer, args.device)
        row = {
            "event": "epoch", "epoch": epoch, "train_loss": epoch_loss / max(1, epoch_steps),
            "train_sec": round(train_sec, 1), "steps": global_step, **{f"val_{k}": v for k, v in val.items()},
        }
        history.append(row)
        logger.log(**row)
        print(f"[epoch {epoch}] loss={row['train_loss']:.4f} val_rsum={val['rsum']:.2f} "
              f"i2t={val['i2t_r1']:.2f}/{val['i2t_r5']:.2f}/{val['i2t_r10']:.2f} "
              f"t2i={val['t2i_r1']:.2f}/{val['t2i_r5']:.2f}/{val['t2i_r10']:.2f} ({train_sec:.0f}s)")

        payload = {
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "epoch": epoch,
            "global_step": global_step,
            "val": val,
            "best_rsum": best_rsum,
            "history": history,
            "rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }
        if args.method == "dod":
            payload["dod_schedule_idx"] = model.dod_width._schedule_idx
        save_checkpoint(model, os.path.join(args.output_dir, "last.pt"), **payload)
        if val["rsum"] > best_rsum:
            best_rsum = val["rsum"]
            save_checkpoint(model, os.path.join(args.output_dir, "best.pt"), **payload)
        if stop:
            break

    # final test evaluation uses the best-validation checkpoint
    best_path = os.path.join(args.output_dir, "best.pt")
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location="cpu")
        load_model_state(model, ckpt["model"])
        print(f"[eval] restored best checkpoint from {best_path}", flush=True)

    test_full = evaluate_loaders(model, test_image_loader, test_text_loader, tokenizer, args.device)
    print(f"[test full] {json.dumps(test_full)}")
    logger.log(event="test_full", **test_full)

    sweep = []
    if args.method == "baseline":
        from .model import patch_model

        patch_model(model, kernel_ratio=args.kernel_ratio, seed=args.seed)
        model = model.to(args.device)

    widths = [int(x) for x in args.sweep_widths.split(",") if x.strip()]
    for width in widths:
        set_fixed_width(model, width)
        metrics = evaluate_loaders(
            model, test_image_loader, test_text_loader, tokenizer, args.device, width=width
        )
        sweep.append({"width": width, **metrics})
        logger.log(event="sweep", width=width, **metrics)
        print(f"[sweep w={width}] rsum={metrics['rsum']:.2f} "
              f"i2t={metrics['i2t_r1']:.2f}/{metrics['i2t_r5']:.2f}/{metrics['i2t_r10']:.2f} "
              f"t2i={metrics['t2i_r1']:.2f}/{metrics['t2i_r5']:.2f}/{metrics['t2i_r10']:.2f}")

    sweep_mode = "posthoc_dod" if args.method == "baseline" else "trained_subnets"
    summary = {
        "args": vars(args),
        "meta": meta,
        "history": history,
        "best_val_rsum": best_rsum,
        "test_full": test_full,
        "sweep": sweep,
        "sweep_mode": sweep_mode,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.close()


if __name__ == "__main__":
    main()
