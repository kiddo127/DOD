#!/usr/bin/env python
"""Estimate total training MACs per method for the current Flickr30K protocol.

Training cost proxy: every trainable subnet counts 3x its forward MACs
(forward + backward), a no-grad teacher counts 1x.  Sampling is deterministic
given (seed, epoch, it), so this reproduces the actual runs.
"""

import argparse
import math
from types import SimpleNamespace

import torch

from clipdod.elastic.configs import sample_configs
from clipdod.macs import dod_macs, elastic_macs, full_macs
from clipdod.width import DODWidth

METHODS = ("baseline", "dod", "snn", "usnet", "ofa", "matformer", "fjord")
STEPS_PER_EPOCH = 29000 // 128


def args_for(method, epochs):
    return SimpleNamespace(
        method=method, seed=42, widths="0.25,0.5,0.75,1.0", w_min=0.25,
        num_sample=4, prog_epochs=epochs, elastic_depth=12,
        matformer_scales="0.125,0.25,0.5,1.0",
        fjord_p="0.2,0.4,0.6,0.8,1.0", fjord_continuous=False,
    )


def elastic_total(method, epochs, steps=STEPS_PER_EPOCH):
    args = args_for(method, epochs)
    full = full_macs()
    total = 0.0
    for epoch in range(epochs):
        for it in range(steps):
            cfgs = sample_configs(method, epoch, it, args)
            if method == "fjord" and any(c.embed_mult < 1.0 - 1e-9 for c in cfgs):
                total += full  # no-grad teacher
            total += 3.0 * sum(elastic_macs(c) for c in cfgs)
    return total


def dod_total(epochs, anchor_every=4, steps=STEPS_PER_EPOCH):
    width = DODWidth(head_dim=64, kernel_ratio=0.25, seed=42)
    total = 0.0
    step = 0
    for _ in range(epochs):
        for _ in range(steps):
            if step % anchor_every == 0:
                w = width.head_dim
            else:
                w = width.sample()
            total += 3.0 * dod_macs(w)
            step += 1
    return total


def matched_epochs(method, target, max_epochs=80):
    if method == "baseline":
        per_epoch = 3.0 * full_macs() * STEPS_PER_EPOCH
        return math.ceil(target / per_epoch)
    if method == "dod":
        for e in range(1, max_epochs + 1):
            if dod_total(e) >= target:
                return e
        return max_epochs
    for e in range(1, max_epochs + 1):
        if elastic_total(method, e) >= target:
            return e
    return max_epochs


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=10)
    args = p.parse_args()
    full = full_macs()

    totals = {}
    totals["baseline"] = 3.0 * full * args.epochs * STEPS_PER_EPOCH
    totals["dod"] = dod_total(args.epochs)
    for method in ("snn", "usnet", "ofa", "matformer", "fjord"):
        totals[method] = elastic_total(method, args.epochs)

    target = max(totals.values())
    target_method = max(totals, key=totals.get)
    print(f"full forward MACs = {full / 1e9:.3f} GMACs")
    print(f"steps/epoch = {STEPS_PER_EPOCH}, current epochs = {args.epochs}")
    print(f"target = {target_method} total = {target / 1e9:.1f} GMACs\n")
    print(f"{'method':10s} {'total GMACs':>12s} {'x full@10ep':>12s} {'matched epochs':>15s}")
    for method in METHODS:
        matched = args.epochs if method == target_method else matched_epochs(method, target)
        print(f"{method:10s} {totals[method] / 1e9:12.1f} "
              f"{totals[method] / (3 * full * args.epochs * STEPS_PER_EPOCH):12.2f} "
              f"{matched:15d}")
    # Fine-grained matched total for the target method itself
    print(f"\n[{target_method}] per-epoch totals (GMACs): " +
          ", ".join(f"{e}:{elastic_total(target_method, e) / 1e9:.0f}"
                    for e in range(1, args.epochs + 1)))


if __name__ == "__main__":
    main()
