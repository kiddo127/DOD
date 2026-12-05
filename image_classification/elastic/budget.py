"""Equal-training-FLOPs budget planner.

Measures the forward+backward FLOPs of one optimisation step for DOD and the
five elastic-width baselines with ``torch.utils.flop_counter.FlopCounterMode``,
then solves for the number of epochs that matches a reference budget::

    epochs_method = base_epochs * FLOPs_per_step(reference) / FLOPs_per_step(method)

The default reference is a full-width DeiT-Base (``full``) trained for 300
epochs. Every method uses the same batch size and number of steps per epoch, so
equal per-step FLOPs implies equal total training FLOPs.

Notes:
  * ``FlopCounterMode`` counts matmul/conv-class operations. LayerNorm, GELU,
    softmax and residual adds are not counted; the omission is identical for
    every method.
  * OFA's progressive shrinking is integrated over a fraction of training
    (``--prog-frac``, default 50/300), so its cost estimate does not depend on
    how many epochs OFA itself receives.
  * Run from the repository root::

        python -m elastic.budget --model vit_base --base-method full --base-epochs 300
"""

import argparse
import json
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

from elastic.model import build_elastic_model
from elastic.subnets import (SubnetConfig, fjord_config, full_config,
                             parse_float_list, sample_configs)
from elastic.train import task_loss
from models_dod import create_model as create_dod_model

ELASTIC_METHODS = ["snn", "usnet", "ofa", "matformer", "fjord"]
METHODS = ["full", "dod"] + ELASTIC_METHODS


def get_args_parser():
    p = argparse.ArgumentParser("Equal-FLOPs epoch planner")
    p.add_argument("--model", default="vit_base")
    p.add_argument("--base-method", default="full", choices=METHODS,
                   help="reference method whose total FLOPs are fixed")
    p.add_argument("--base-epochs", default=300, type=int,
                   help="epochs the reference trains for")
    p.add_argument("--methods", default=",".join(METHODS),
                   help="comma-separated methods to plan")
    p.add_argument("--iters", default=16, type=int,
                   help="iterations averaged per method (OFA: per sampled epoch)")
    p.add_argument("--epoch-samples", default=24, type=int,
                   help="epochs sampled across the OFA schedule")
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--batch-size", default=2, type=int,
                   help="dummy batch for FLOP counting (FLOPs scale linearly)")
    p.add_argument("--device", default="cuda")
    p.add_argument("--json", default="budget_plan.json")
    # Method hyperparameters (must match the training run)
    p.add_argument("--widths", default="0.25,0.5,0.75,1.0")
    p.add_argument("--w-min", default=0.25, type=float)
    p.add_argument("--num-sample", default=4, type=int)
    p.add_argument("--matformer-scales", default="0.125,0.25,0.5,1.0")
    p.add_argument("--fjord-p", default="0.2,0.4,0.6,0.8,1.0")
    p.add_argument("--prog-frac", default=50.0 / 300.0, type=float,
                   help="OFA progressive-shrinking fraction of total training")
    p.add_argument("--kernel-ratio", default=0.25, type=float,
                   help="DOD core ratio")
    return p


def method_args(args, method, epoch, prog_epochs, depth):
    return SimpleNamespace(
        elastic_method=method, seed=args.seed, elastic_depth=depth,
        widths=args.widths, w_min=args.w_min, num_sample=args.num_sample,
        prog_epochs=prog_epochs, matformer_scales=args.matformer_scales,
        fjord_p=args.fjord_p, fjord_continuous=False,
        kd_ratio=1.0, kd_lambda=0.5, kd_t=4.0, bce_loss=False)


def measure_elastic_step(model, criterion, x, y, cfg_args, method, epoch, it):
    if method == "full":
        cfgs = [full_config()]
    else:
        cfgs = sample_configs(cfg_args, epoch, it)
    counter = FlopCounterMode(display=False)
    with counter:
        if method == "fjord" and any(c.embed_mult < 1.0 - 1e-9 for c in cfgs):
            model.set_subnet(full_config())
            with torch.no_grad():
                model(x)
        for cfg in cfgs:
            model.set_subnet(cfg)
            out = model(x)
            loss = task_loss(criterion, out, y)
            loss.backward()
            model.zero_grad(set_to_none=True)
    return counter.get_total_flops()


def measure_config_step(model, criterion, x, y, cfgs, method):
    counter = FlopCounterMode(display=False)
    with counter:
        if method == "fjord" and any(c.embed_mult < 1.0 - 1e-9 for c in cfgs):
            model.set_subnet(full_config())
            with torch.no_grad():
                model(x)
        for cfg in cfgs:
            model.set_subnet(cfg)
            out = model(x)
            loss = task_loss(criterion, out, y)
            loss.backward()
            model.zero_grad(set_to_none=True)
    return counter.get_total_flops()


def measure_dod_step(model, criterion, x, y, h=None):
    if h is not None:
        # Deterministic width: enumerate the expectation instead of sampling.
        heads = model.num_heads
        for blk in model.blocks:
            blk.attn.head_mask_point = h
            blk.attn.head_index = None
            blk.mlp.mlp_mask_point = h * heads * 4
            blk.mlp.mlp_index = None
        model.generate_mask = lambda progress=1.0: None
    counter = FlopCounterMode(display=False)
    with counter:
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        model.zero_grad(set_to_none=True)
    return counter.get_total_flops()


def measure_elastic_method(args, model, method, device):
    criterion = nn.CrossEntropyLoss()
    x = torch.randn(args.batch_size, 3, 224, 224, device=device)
    y = torch.randint(0, 1000, (args.batch_size,), device=device)
    depth = len(model.blocks)

    if method == "ofa":
        prog_epochs = max(1, int(round(args.prog_frac * args.base_epochs)))
        epochs = [int(round(i * (args.base_epochs - 1) / max(1, args.epoch_samples - 1)))
                  for i in range(args.epoch_samples)]
        values = []
        for e in epochs:
            cfg_args = method_args(args, method, e, prog_epochs, depth)
            for it in range(args.iters):
                values.append(measure_elastic_step(model, criterion, x, y, cfg_args, method, e, it))
    elif method == "matformer":
        # one scale per step, drawn uniformly: average over every scale exactly
        cfgs = [SubnetConfig(1.0, s, 1.0, "floor", f"mat_{s:g}")
                for s in parse_float_list(args.matformer_scales)]
        values = [measure_config_step(model, criterion, x, y, [c], method)
                  for c in cfgs]
    elif method == "fjord":
        from elastic.subnets import fjord_config
        cfgs = [fjord_config(p) for p in parse_float_list(args.fjord_p)]
        values = [measure_config_step(model, criterion, x, y, [c], method)
                  for c in cfgs]
    else:
        cfg_args = method_args(args, method, 0, 0, depth)
        values = [measure_elastic_step(model, criterion, x, y, cfg_args, method, 0, it)
                  for it in range(args.iters)]

    model.set_subnet(full_config())
    model.zero_grad(set_to_none=True)
    return sum(values) / len(values)


def measure_dod_method(args, model, device):
    criterion = nn.CrossEntropyLoss()
    x = torch.randn(args.batch_size, 3, 224, 224, device=device)
    y = torch.randint(0, 1000, (args.batch_size,), device=device)
    head_dim = model.embed_dim // model.num_heads
    lo = max(1, int(round(head_dim * args.kernel_ratio)))
    # DOD samples h uniformly from [lo, head_dim]; FLOPs are linear in h, so
    # enumerating every integer width gives the exact expected step cost.
    hs = list(range(lo, head_dim + 1))
    values = [measure_dod_step(model, criterion, x, y, h) for h in hs]
    model.zero_grad(set_to_none=True)
    return sum(values) / len(values)


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    if args.base_method not in methods:
        methods.append(args.base_method)

    flops = {}
    if methods:
        elastic_model = build_elastic_model(args.model, num_classes=1000).to(device).train()
        for m in methods:
            if m == "dod":
                continue
            flops[m] = measure_elastic_method(args, elastic_model, m, device)
            print(f"{m:10s} {flops[m] / 1e9:10.3f} GFLOPs/step", flush=True)
        del elastic_model
        torch.cuda.empty_cache()

    if "dod" in methods:
        dod_model = create_dod_model(args.model, pretrained=False, num_classes=1000,
                                     kernel_ratio=args.kernel_ratio).to(device).train()
        flops["dod"] = measure_dod_method(args, dod_model, device)
        print(f"{'dod':10s} {flops['dod'] / 1e9:10.3f} GFLOPs/step", flush=True)
        del dod_model

    base_flops = flops[args.base_method]
    results = {}
    print(f"\nreference: {args.base_method} x {args.base_epochs} epochs")
    print(f"{'method':<10} {'GFLOPs/step':>12} {'ratio':>8} {'epochs':>7} {'dev':>8}")
    for m in methods:
        ratio = base_flops / flops[m]
        epochs = max(1, int(round(args.base_epochs * ratio)))
        dev = epochs * flops[m] / (args.base_epochs * base_flops) - 1.0
        results[m] = {
            "flops_per_step": flops[m],
            "ratio_to_base": flops[m] / base_flops,
            "epochs": epochs,
            "deviation_from_base": dev,
        }
        print(f"{m:<10} {flops[m] / 1e9:12.3f} {flops[m] / base_flops:8.4f} "
              f"{epochs:7d} {dev * 100:7.2f}%")

    plan = {
        "model": args.model,
        "base_method": args.base_method,
        "base_epochs": args.base_epochs,
        "batch_size": args.batch_size,
        "prog_frac": args.prog_frac,
        "hyperparams": {
            "widths": args.widths,
            "w_min": args.w_min,
            "num_sample": args.num_sample,
            "matformer_scales": args.matformer_scales,
            "fjord_p": args.fjord_p,
            "kernel_ratio": args.kernel_ratio,
        },
        "methods": results,
        "note": ("epochs equalise total forward+backward FLOPs against "
                 f"{args.base_method} x {args.base_epochs} epochs; "
                 f"OFA prog_epochs = round({args.prog_frac:.6f} * epochs)"),
    }
    out = os.path.abspath(args.json)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    with open(out, "w") as f:
        json.dump(plan, f, indent=2)
    print(f"\nwrote {out}")

    worst = max(abs(v["deviation_from_base"]) for v in results.values())
    if worst > 0.02:
        print(f"WARNING: worst FLOPs deviation {worst:.2%} > 2% (epoch rounding)")
    return plan


if __name__ == "__main__":
    main(get_args_parser().parse_args())
