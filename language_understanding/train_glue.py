"""Train plain (baseline) or DOD RoBERTa on a GLUE task.

Recipe mirrors the ESM/WUDI experts: AdamW lr 1e-5, 10 epochs, linear decay,
wd 0.01, clip 1.0, batch 32, max_len 128, fp32, seed 42, 90/10 train/dev split,
official validation as test.
"""

import argparse
import json
import os
import random

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from transformers import AutoTokenizer

from dod.data import TASKS, build_datasets, make_loader
from dod.elastic import ELASTIC_METHODS, build_elastic_roberta, full_width
from dod.elastic.train import train_epoch_elastic
from dod.engine import build_optimizer, build_scheduler, evaluate, train_epoch
from dod.model import WEIGHTS, build_dod_model, build_plain_model, checkpoint_meta, save_checkpoint


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--method", choices=["baseline", "dod", *ELASTIC_METHODS], default="dod")
    p.add_argument("--model", default="roberta-base")
    p.add_argument("--kernel-ratio", type=float, default=0.125,
                   help="DOD core ratio: per-head width is uniform in [round(head_dim*r), head_dim]")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--pad", choices=["fixed", "dynamic"], default="fixed")
    p.add_argument("--bucket", action="store_true", help="length-grouped batching (use with --pad dynamic)")
    p.add_argument("--attn-impl", choices=["eager", "sdpa"], default="eager")
    p.add_argument("--layout", choices=["headmajor", "hub"], default="hub")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-eval-batches", type=int, default=None)
    p.add_argument("--log-every", type=int, default=100)
    # elastic-width methods
    p.add_argument("--widths", default="0.25,0.5,0.75,1.0")
    p.add_argument("--w-min", type=float, default=0.25)
    p.add_argument("--num-sample", type=int, default=4)
    p.add_argument("--prog-epochs", type=int, default=0, help="OFA progressive shrink schedule (0 = epochs)")
    p.add_argument("--matformer-scales", default="0.125,0.25,0.5,1.0")
    p.add_argument("--fjord-p", default="0.2,0.4,0.6,0.8,1.0")
    p.add_argument("--fjord-continuous", action="store_true")
    p.add_argument("--kd-ratio", type=float, default=1.0)
    p.add_argument("--kd-lambda", type=float, default=0.5)
    p.add_argument("--kd-t", type=float, default=4.0)
    p.add_argument("--nested-init", nargs="?", const="auto", default="auto",
                   help="order-only (sorted) initialization; default 'auto' reads "
                        "outs/order_init/<task>/init, or pass a checkpoint directory")
    p.add_argument("--no-nested-init", action="store_true",
                   help="disable the default order-only initialization")
    p.add_argument("--full-anchor-every", type=int, default=0,
                   help="DOD: use the full-width subnet every K steps (0 = never)")
    p.add_argument("--resume", default=None,
                   help="continue training from a checkpoint directory: loads its weights and "
                        "seeds the best-score tracker with its dev score; a fresh optimizer and "
                        "linear-decay schedule run over --epochs more epochs")
    return p.parse_args()


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    out_dir = args.out_dir or os.path.join("outs", args.method, args.task)
    os.makedirs(out_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    train_ds, dev_ds, test_ds, spec = build_datasets(
        args.task, tokenizer, max_len=args.max_len, val_ratio=args.val_ratio
    )

    is_elastic = args.method in ELASTIC_METHODS
    if is_elastic:
        model = build_elastic_roberta(args.model, num_labels=spec.num_labels)
        args.elastic_depth = model.config.num_hidden_layers
        args.prog_epochs = args.prog_epochs or args.epochs
    elif args.method == "dod":
        model = build_dod_model(
            args.model,
            num_labels=spec.num_labels,
            kernel_ratio=args.kernel_ratio,
            attn_impl=args.attn_impl,
            seed=args.seed,
            layout=args.layout,
        )
    else:
        model = build_plain_model(args.model, num_labels=spec.num_labels)

    init_dir = None
    if not args.no_nested_init and args.nested_init is not None:
        init_dir = (os.path.join("outs", "order_init", args.task, "init")
                    if args.nested_init == "auto" else args.nested_init)
    if init_dir:
        from dod.model import permute_state_dict

        sd = torch.load(os.path.join(init_dir, "pytorch_model.bin"), map_location="cpu")
        sd = {k: v for k, v in sd.items() if k.startswith("roberta.")}
        if args.method == "dod" and args.layout == "hub":
            sd = permute_state_dict(sd, model.config)
        missing, unexpected = model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if not k.startswith("classifier.")]
        if missing or unexpected:
            raise RuntimeError(f"init checkpoint mismatch: missing={missing} unexpected={unexpected}")
        print(f"[{args.method}/{args.task}] nested-prefix init from {init_dir}")

    resume_epoch = 0
    if args.resume:
        if init_dir:
            raise SystemExit("--resume and --nested-init are mutually exclusive")
        from dod.model import permute_state_dict

        sd = torch.load(os.path.join(args.resume, WEIGHTS), map_location="cpu")
        if args.method == "dod" and args.layout == "hub":
            sd = permute_state_dict(sd, model.config)
        model.load_state_dict(sd, strict=True)
        resume_epoch = int(checkpoint_meta(args.resume).get("epoch") or 0)
        print(f"[{args.method}/{args.task}] resumed from {args.resume} (epoch {resume_epoch})")
    model.to(device)

    pad_len = args.max_len if args.pad == "fixed" else None
    train_loader = make_loader(
        train_ds, tokenizer, args.batch_size, pad_len, shuffle=True,
        num_workers=args.num_workers, bucket=args.bucket, seed=args.seed,
    )
    dev_loader = make_loader(
        dev_ds, tokenizer, args.batch_size, args.max_len, shuffle=False, num_workers=args.num_workers
    )
    test_loader = make_loader(
        test_ds, tokenizer, args.batch_size, args.max_len, shuffle=False, num_workers=args.num_workers
    )

    optimizer = build_optimizer(model, args.lr, args.weight_decay)
    total_steps = args.epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, total_steps)

    print(f"[{args.method}/{args.task}] train={len(train_ds)} dev={len(dev_ds)} test={len(test_ds)} "
          f"steps/epoch={len(train_loader)} total={total_steps}")

    elastic_meta = {}
    if is_elastic:
        elastic_meta = {
            "widths": args.widths,
            "w_min": args.w_min,
            "num_sample": args.num_sample,
            "prog_epochs": args.prog_epochs,
            "matformer_scales": args.matformer_scales,
            "fjord_p": args.fjord_p,
            "fjord_continuous": args.fjord_continuous,
            "kd_ratio": args.kd_ratio,
            "kd_lambda": args.kd_lambda,
            "kd_t": args.kd_t,
        }

    best_score, best_epoch = -1.0, -1
    history = []
    if args.resume:
        dev0 = evaluate(model, dev_loader, spec.metric, device, bf16=args.bf16,
                        max_batches=args.max_eval_batches)
        best_score, best_epoch = dev0["averaged_scores"], resume_epoch
        save_checkpoint(model, os.path.join(out_dir, "best"), args.model, args.method,
                        task=args.task, epoch=best_epoch, **elastic_meta)
        print(f"[{args.method}/{args.task}] initial dev {spec.metric} {best_score:.4f} "
              f"(kept as best until a later epoch beats it)", flush=True)
    for epoch in range(args.epochs):
        if hasattr(train_loader.batch_sampler, "set_epoch"):
            train_loader.batch_sampler.set_epoch(epoch)
        if is_elastic:
            stats = train_epoch_elastic(
                model, train_loader, optimizer, scheduler, device,
                method=args.method, args=args, epoch=epoch,
                bf16=args.bf16, max_batches=args.max_train_batches,
            )
            full_width(model)
        else:
            anchor_fn = None
            if args.method == "dod" and args.full_anchor_every > 0:
                every = args.full_anchor_every

                def anchor_fn(s, _every=every):
                    model.dod_state.force_full = s % _every == 0
            stats = train_epoch(
                model, train_loader, optimizer, scheduler, device,
                bf16=args.bf16, max_batches=args.max_train_batches,
                anchor_fn=anchor_fn, step_offset=epoch * len(train_loader),
            )
        dev = evaluate(model, dev_loader, spec.metric, device, bf16=args.bf16, max_batches=args.max_eval_batches)
        score = dev["averaged_scores"]
        history.append({"epoch": epoch + 1, **stats, **{f"dev_{k}": v for k, v in dev.items()}})
        print(f"epoch {epoch+1:02d} | train loss {stats['loss']:.4f} | {stats['seconds']:.1f}s | "
              f"dev {spec.metric} {score:.4f} (loss {dev['loss']:.4f})")
        if score > best_score:
            best_score, best_epoch = score, resume_epoch + epoch + 1
            save_checkpoint(model, os.path.join(out_dir, "best"), args.model, args.method,
                            task=args.task, epoch=best_epoch, **elastic_meta)
        save_checkpoint(model, os.path.join(out_dir, "last"), args.model, args.method,
                        task=args.task, epoch=resume_epoch + epoch + 1, **elastic_meta)

    # Test with the best checkpoint (reload to be exact).
    from dod.model import load_dod_checkpoint

    best_dir = os.path.join(out_dir, "best")
    if is_elastic:
        eval_model = build_elastic_roberta(args.model, num_labels=spec.num_labels)
        eval_model.load_state_dict(torch.load(os.path.join(best_dir, "pytorch_model.bin"), map_location="cpu"))
        full_width(eval_model)
    elif args.method == "dod":
        eval_model, _ = load_dod_checkpoint(best_dir, spec.num_labels, attn_impl=args.attn_impl)
    else:
        eval_model = build_plain_model(args.model, num_labels=spec.num_labels)
        eval_model.load_state_dict(torch.load(os.path.join(best_dir, "pytorch_model.bin"), map_location="cpu"))
    eval_model.to(device)
    test = evaluate(eval_model, test_loader, spec.metric, device, bf16=args.bf16,
                    max_batches=args.max_eval_batches)

    result = {
        "task": args.task,
        "method": args.method,
        "model": args.model,
        "nested_init": init_dir,
        "resume": args.resume,
        "kernel_ratio": args.kernel_ratio if args.method == "dod" else None,
        "elastic_args": elastic_meta or None,
        "full_anchor_every": args.full_anchor_every if args.method == "dod" else None,
        "pad": args.pad,
        "bf16": args.bf16,
        "attn_impl": args.attn_impl,
        "best_epoch": best_epoch,
        "best_dev": best_score,
        "test": test,
        "history": history,
    }
    with open(os.path.join(out_dir, "metrics.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"[{args.method}/{args.task}] test {spec.metric}: {test['averaged_scores']:.4f} "
          f"({json.dumps({k: round(v, 4) for k, v in test.items() if isinstance(v, float)})})")


if __name__ == "__main__":
    main()
