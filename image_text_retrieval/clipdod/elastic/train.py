"""Train the five elastic-width methods on image-text retrieval.

One optimizer step per batch: every sampled subnet gets its own forward and
backward, and every loss is divided by the number of subnets.  See
``configs.py`` for the per-method sampling and ``losses.py`` for the CLIP
contrastive distillation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from ..data import TrainDataset, build_train_transform, load_index
from ..model import load_model_state, save_checkpoint, write_meta
from ..retrieval import build_eval_loaders, evaluate_loaders
from ..train import make_optimizer, make_scheduler
from ..utils import JsonlLogger, seed_all, setup_offline
from .configs import ELASTIC_METHODS, eval_grid, full_config, sample_configs
from .losses import (
    contrastive_logits,
    symmetric_kd,
    symmetric_soft_ce,
    task_loss,
)
from .model import active_params, build_elastic_model, full_width, set_config


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--method", choices=ELASTIC_METHODS, required=True)
    p.add_argument("--data-root", default=os.environ.get("CLIP_DOD_DATA_ROOT", "data/flickr30k"))
    p.add_argument("--weights", default=os.environ.get("CLIP_DOD_WEIGHTS", "checkpoints/ViT-B-16.pt"))
    p.add_argument("--init-state", default=None,
                   help="optional state_dict checkpoint applied before elastic training "
                        "(e.g. a nested-prefix reordered model)")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--wd", type=float, default=0.01)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--eval-workers", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=256)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--resume", default=None, help="path to last.pt/best.pt to continue from")
    p.add_argument("--limit-train", type=int, default=None)
    p.add_argument("--limit-val", type=int, default=None)
    p.add_argument("--log-every", type=int, default=23)
    p.add_argument("--zero-shot-first", action="store_true")
    p.add_argument("--embed-out-elastic", action="store_true",
                   help="shrink the final shared projection output width with "
                        "embed_mult so both towers emit a narrower embedding dim")

    p.add_argument("--widths", default="0.25,0.5,0.75,1.0")
    p.add_argument("--w-min", type=float, default=0.25)
    p.add_argument("--num-sample", type=int, default=4)
    p.add_argument("--prog-epochs", type=int, default=None)
    p.add_argument("--elastic-depth", type=int, default=None)
    p.add_argument("--matformer-scales", default="0.125,0.25,0.5,1.0")
    p.add_argument("--fjord-p", default="0.2,0.4,0.6,0.8,1.0")
    p.add_argument("--fjord-continuous", action="store_true")
    p.add_argument("--kd-ratio", type=float, default=1.0)
    p.add_argument("--kd-lambda", type=float, default=0.5)
    p.add_argument("--kd-t", type=float, default=4.0)
    return p.parse_args()


def _subnet_loss(method, j, student_i, student_t, kd, teacher):
    """Return the loss for subnet j and update teacher state when j == 0."""
    task = task_loss(student_i, student_t)
    if method in ("snn", "matformer"):
        return task, teacher
    if method == "usnet":
        if j == 0:
            teacher["p_i"] = F.softmax(student_i.detach().float(), dim=-1)
            teacher["p_t"] = F.softmax(student_t.detach().float(), dim=-1)
            return task, teacher
        return symmetric_soft_ce(student_i, student_t, teacher["p_i"], teacher["p_t"]), teacher
    if method == "ofa":
        if j == 0:
            teacher["i"] = student_i.detach()
            teacher["t"] = student_t.detach()
            return task, teacher
        loss_kd = symmetric_kd(student_i, student_t, teacher["i"], teacher["t"], kd.kd_t)
        return task + kd.kd_ratio * loss_kd, teacher
    if method == "fjord":
        if teacher.get("i") is None:
            return task, teacher
        loss_kd = symmetric_kd(student_i, student_t, teacher["i"], teacher["t"], kd.kd_t)
        return (1.0 - kd.kd_lambda) * task + kd.kd_lambda * loss_kd, teacher
    raise ValueError(method)


def compute_subnet_losses(model, images, tokens, method, epoch, it, args, kd_cfg):
    """Forward/backward all sampled subnets for one batch; no optimizer step."""
    cfgs = sample_configs(method, epoch, it, args)
    n = len(cfgs)
    teacher = {"i": None, "t": None, "p_i": None, "p_t": None}

    if method == "fjord" and any(c.embed_mult < 1.0 - 1e-9 for c in cfgs):
        full_width(model)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            image_f, text_f, scale = model(images, tokens)
            teacher["i"], teacher["t"] = contrastive_logits(image_f, text_f, scale)

    losses = []
    for j, cfg in enumerate(cfgs):
        set_config(model, cfg)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.bf16):
            image_f, text_f, scale = model(images, tokens)
            student_i, student_t = contrastive_logits(image_f, text_f, scale)
        loss, teacher = _subnet_loss(method, j, student_i, student_t, kd_cfg, teacher)
        (loss / (n * args.grad_accum)).backward()
        losses.append(loss.item())
    return sum(losses) / len(losses), n


def main():
    args = parse_args()
    setup_offline()
    seed_all(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    from open_clip import get_tokenizer

    tokenizer = get_tokenizer("ViT-B-16")
    index = load_index(args.data_root)
    train_items = index["train"][: args.limit_train] if args.limit_train else index["train"]
    val_items = index["val"][: args.limit_val] if args.limit_val else index["val"]
    test_items = index["test"][: args.limit_val] if args.limit_val else index["test"]
    image_root = os.path.join(args.data_root, "images")
    print(f"[data] train={len(train_items)} val={len(val_items)} test={len(test_items)}")

    model = build_elastic_model(args.weights, device=args.device,
                                embed_out_elastic=args.embed_out_elastic)
    if args.init_state:
        ckpt = torch.load(args.init_state, map_location="cpu")
        state = ckpt.get("model", ckpt) if isinstance(ckpt, dict) else ckpt
        load_model_state(model, state)
        print(f"[init-state] loaded {args.init_state}")
    model.train()
    optimizer = make_optimizer(model, args.lr, args.wd)

    train_ds = TrainDataset(train_items, image_root, build_train_transform(), seed=args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        drop_last=len(train_ds) >= args.batch_size,
        num_workers=args.workers, pin_memory=True,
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
        model.load_state_dict(ckpt["model"], strict=True)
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

    if args.prog_epochs is None:
        args.prog_epochs = args.epochs
    if args.elastic_depth is None:
        args.elastic_depth = model.elastic.vision.num_layers
    # stash the KD hyperparameters on a config object consumed by _subnet_loss
    kd_cfg = type("KD", (), {"kd_ratio": args.kd_ratio,
                             "kd_lambda": args.kd_lambda, "kd_t": args.kd_t})()

    logger = JsonlLogger(os.path.join(args.output_dir, "metrics.jsonl"))
    meta = {
        "method": args.method,
        "data": os.path.basename(os.path.normpath(args.data_root)),
        "batch_size": args.batch_size,
        "lr": args.lr,
        "seed": args.seed,
        "widths": args.widths,
        "w_min": args.w_min,
        "num_sample": args.num_sample,
        "prog_epochs": args.prog_epochs,
        "matformer_scales": args.matformer_scales,
        "fjord_p": args.fjord_p,
        "kd_ratio": args.kd_ratio,
        "kd_lambda": args.kd_lambda,
        "kd_t": args.kd_t,
        "embed_out_elastic": bool(args.embed_out_elastic),
        "init_state": args.init_state,
        "vision_heads": model.elastic.vision.num_heads,
        "text_heads": model.elastic.text.num_heads,
        "note": ("OFA w_low=1-(1-w_min)*epoch/prog_epochs; with prog_epochs=epochs "
                 "the lowest width is not reached"),
    }
    write_meta(os.path.join(args.output_dir, "elastic_config.json"), meta)
    print(f"[meta] {json.dumps(meta)}")

    if args.zero_shot_first:
        full_width(model)
        zs = evaluate_loaders(model, test_image_loader, test_text_loader, tokenizer, args.device)
        print(f"[zero-shot] {json.dumps(zs)}")
        logger.log(event="zero_shot", **zs)

    micro = 0
    stop = False
    for epoch in range(start_epoch, args.epochs):
        train_ds.set_epoch(epoch)
        optimizer.zero_grad(set_to_none=True)
        epoch_loss, epoch_steps = 0.0, 0
        t0 = time.time()
        for it, (images, captions) in enumerate(train_loader):
            images = images.to(args.device, non_blocking=True)
            tokens = tokenizer(list(captions)).to(args.device)
            mean_loss, n = compute_subnet_losses(
                model, images, tokens, args.method, epoch, it, args, kd_cfg
            )

            micro += 1
            if micro % args.grad_accum != 0:
                continue
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            epoch_loss += mean_loss
            epoch_steps += 1
            if global_step % args.log_every == 0:
                logger.log(
                    event="step", epoch=epoch, step=global_step, loss=mean_loss,
                    lr=scheduler.get_last_lr()[0], n_subnets=n,
                    head_dim=model.elastic.vision.head_dim(0),
                    embed_width=model.elastic.vision.hidden_width(),
                    grad_norm=float(grad_norm),
                )
            global_step += 1
            if args.max_steps and global_step >= args.max_steps:
                stop = True
                break
        train_sec = time.time() - t0

        model.eval()
        full_width(model)
        val = evaluate_loaders(model, val_image_loader, val_text_loader, tokenizer, args.device)
        model.train()
        row = {
            "event": "epoch", "epoch": epoch,
            "train_loss": epoch_loss / max(1, epoch_steps),
            "train_sec": round(train_sec, 1), "steps": global_step,
            **{f"val_{k}": v for k, v in val.items()},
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
        save_checkpoint(model, os.path.join(args.output_dir, "last.pt"), **payload)
        if val["rsum"] > best_rsum:
            best_rsum = val["rsum"]
            save_checkpoint(model, os.path.join(args.output_dir, "best.pt"), **payload)
        if stop:
            break

    best_path = os.path.join(args.output_dir, "best.pt")
    if os.path.exists(best_path):
        ckpt = torch.load(best_path, map_location="cpu")
        model.load_state_dict(ckpt["model"], strict=True)
        print(f"[eval] restored best checkpoint from {best_path}", flush=True)

    model.eval()
    full_width(model)
    test_full = evaluate_loaders(model, test_image_loader, test_text_loader, tokenizer, args.device)
    print(f"[test full] {json.dumps(test_full)}")
    logger.log(event="test_full", **test_full)

    sweep = []
    for cfg in eval_grid(args.method, args):
        set_config(model, cfg)
        metrics = evaluate_loaders(model, test_image_loader, test_text_loader, tokenizer, args.device)
        entry = {
            "label": cfg.label,
            "config": cfg.as_dict(),
            "active_params": active_params(model, cfg),
            **metrics,
        }
        sweep.append(entry)
        logger.log(event="sweep", **entry)
        print(f"[sweep {cfg.label}] rsum={metrics['rsum']:.2f} "
              f"i2t={metrics['i2t_r1']:.2f}/{metrics['i2t_r5']:.2f}/{metrics['i2t_r10']:.2f} "
              f"t2i={metrics['t2i_r1']:.2f}/{metrics['t2i_r5']:.2f}/{metrics['t2i_r10']:.2f}")
    full_width(model)

    summary = {
        "args": vars(args),
        "meta": meta,
        "history": history,
        "best_val_rsum": best_rsum,
        "test_full": test_full,
        "sweep": sweep,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    logger.close()


if __name__ == "__main__":
    main()
