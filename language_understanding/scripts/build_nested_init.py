"""Build a densely nested (every-prefix) reconstruction of pretrained RoBERTa.

Writes a plain HF-format checkpoint whose encoder weights are re-ordered and
re-fitted so that every prefix width (per-head dim in [attn_min, 64], FFN hidden
in [mlp_min, 3072]) approximates the original full-width function.

Run: python scripts/build_nested_init.py --task stsb --out-dir outs/nested_init/stsb/init
"""

import argparse
import json
import os
import random
import sys
import time

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from transformers import AutoTokenizer

from dod.data import TASKS, build_datasets
from dod.nested_init import NestedInitConfig, RobertaNestedInit


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--model", default="roberta-base")
    p.add_argument("--out-dir", default=None)
    p.add_argument("--calib-size", type=int, default=256)
    p.add_argument("--heldout-size", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--val-ratio", type=float, default=0.1)
    p.add_argument("--attn-min", type=int, default=8)
    p.add_argument("--mlp-min", type=int, default=384)
    p.add_argument("--full-weight", type=float, default=0.4)
    p.add_argument("--ridge-rel", type=float, default=1e-4)
    p.add_argument("--cg-iters", type=int, default=40)
    p.add_argument("--cg-tol", type=float, default=1e-5)
    p.add_argument("--score", choices=["var", "mean_abs"], default="var")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", choices=["float32", "float64"], default="float32")
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--no-reconstruct", action="store_true",
                   help="ablation: only rank (MLP permutation, attention PCA), no refit")
    p.add_argument("--order-only", action="store_true",
                   help="only rank (paired permutations of QK / VO / MLP), no re-basis or refit")
    p.add_argument("--no-attn", action="store_true", help="ablation: skip the attention pair init")
    p.add_argument("--no-mlp", action="store_true", help="ablation: skip the MLP init")
    return p.parse_args()


def make_batches(dataset, indices, batch_size, max_len, tokenizer):
    """Dynamic padding, similar lengths batched together."""
    rows = sorted(indices, key=lambda i: len(dataset[i]["input_ids"]))
    batches = []
    pad_id = tokenizer.pad_token_id
    for start in range(0, len(rows), batch_size):
        chunk = rows[start:start + batch_size]
        length = min(max_len, max(len(dataset[i]["input_ids"]) for i in chunk))
        ids = torch.full((len(chunk), length), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), length), dtype=torch.long)
        for r, i in enumerate(chunk):
            seq = torch.tensor(dataset[i]["input_ids"][:max_len], dtype=torch.long)
            ids[r, :len(seq)] = seq
            mask[r, :len(seq)] = 1
        batches.append({"input_ids": ids, "attention_mask": mask})
    return batches


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    out_dir = args.out_dir or os.path.join("outs", "nested_init", args.task, "init")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    train_ds, _dev, _test, spec = build_datasets(
        args.task, tokenizer, max_len=args.max_len, val_ratio=args.val_ratio)

    rng = np.random.RandomState(args.seed)
    order = rng.permutation(len(train_ds))
    n_calib = min(args.calib_size, len(order))
    n_held = min(args.heldout_size, len(order) - n_calib)
    calib_idx = order[:n_calib].tolist()
    held_idx = order[n_calib:n_calib + n_held].tolist()

    calib = make_batches(train_ds, calib_idx, args.batch_size, args.max_len, tokenizer)
    held = make_batches(train_ds, held_idx, args.batch_size, args.max_len, tokenizer)
    print(f"[{args.task}] calib {n_calib} examples / {len(calib)} batches, "
          f"heldout {n_held}; labels are NOT used", flush=True)

    cfg = NestedInitConfig(
        attn_min=args.attn_min, mlp_min=args.mlp_min, full_weight=args.full_weight,
        ridge_rel=args.ridge_rel, cg_iters=args.cg_iters, cg_tol=args.cg_tol, score=args.score,
        calib_size=n_calib, heldout_size=n_held, batch_size=args.batch_size,
        max_len=args.max_len, seed=args.seed, device=args.device, dtype=args.dtype,
        do_attn=not args.no_attn, do_mlp=not args.no_mlp, rank_only=args.order_only)
    init = RobertaNestedInit(args.model, num_labels=spec.num_labels, cfg=cfg)
    init.set_calibration(calib)
    init.set_heldout(held)

    t0 = time.time()
    init.reconstruct()
    t_rec = time.time() - t0

    info = {"task": args.task, "calib_examples": n_calib, "heldout_examples": n_held,
            "reconstruct_seconds": round(t_rec, 1), "calib_ids": calib_idx,
            "heldout_ids": held_idx}
    init.save(out_dir, extra=info)
    final = init.drift()
    print(f"[{args.task}] done in {t_rec:.0f}s", flush=True)
    print(f"[{args.task}] heldout full-width drift: {json.dumps(final)}", flush=True)
    print(f"[{args.task}] saved to {out_dir}", flush=True)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"args": vars(args), **info, "drift": final}, f, indent=2)


if __name__ == "__main__":
    main()
