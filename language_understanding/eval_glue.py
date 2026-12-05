"""Evaluate a trained checkpoint.

* DOD checkpoints: full width + truncated per-head widths (``--widths``).
* Elastic checkpoints (snn/usnet/ofa/matformer/fjord): the method's eval grid,
  reported with each subnet's active parameter count.
"""

import argparse
import csv
import json
import os
from types import SimpleNamespace

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from transformers import AutoTokenizer

from dod.data import TASKS, build_datasets, make_loader
from dod.elastic import ELASTIC_METHODS, build_elastic_roberta, eval_grid, full_width
from dod.elastic.train import evaluate_configs
from dod.engine import evaluate
from dod.model import WEIGHTS, checkpoint_meta, load_dod_checkpoint, set_fixed_width


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--checkpoint", required=True, help="checkpoint directory (contains pytorch_model.bin)")
    p.add_argument("--task", required=True, choices=list(TASKS))
    p.add_argument("--widths", default="64,56,48,40,32,24,16",
                   help="DOD: comma-separated per-head widths (full=64)")
    p.add_argument("--kernel-ratio", type=float, default=None)
    p.add_argument("--attn-impl", choices=["eager", "sdpa"], default=None)
    p.add_argument("--posthoc-dod", action="store_true",
                   help="treat a plain baseline checkpoint as a DOD model post-hoc")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-len", type=int, default=128)
    p.add_argument("--bf16", action="store_true")
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None)
    return p.parse_args()


def _write(results, out_path, extra):
    if os.path.dirname(out_path):
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({**extra, "results": results}, f, indent=2)

    csv_path = os.path.splitext(out_path)[0] + ".csv"
    flat = []
    for r in results:
        row = {k: v for k, v in r.items() if k != "config"}
        if "config" in r:
            row.update({f"cfg_{k}": v for k, v in r["config"].items()})
        flat.append(row)
    keys = []
    for row in flat:
        for k in row:
            if k not in keys:
                keys.append(k)
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(flat)
    print(f"wrote {out_path} and {csv_path}")


def main():
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    meta = checkpoint_meta(args.checkpoint)
    method = meta.get("method")
    model_name = meta.get("model_name", "roberta-base")

    tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
    _, _, test_ds, spec = build_datasets(args.task, tokenizer, max_len=args.max_len)
    loader = make_loader(
        test_ds, tokenizer, args.batch_size, args.max_len, shuffle=False,
        num_workers=args.num_workers,
    )

    if method in ELASTIC_METHODS:
        model = build_elastic_roberta(model_name, num_labels=spec.num_labels)
        model.load_state_dict(torch.load(os.path.join(args.checkpoint, WEIGHTS), map_location="cpu"))
        model.to(device)
        full_width(model)

        ns = SimpleNamespace(**(meta.get("elastic_args") or {}), seed=42)
        grid = eval_grid(method, ns)
        results = evaluate_configs(model, loader, spec.metric, device, grid, bf16=args.bf16)
        for r in results:
            print(f"{r['label']:>14s} params={r['active_params'] / 1e6:6.2f}M | "
                  f"{spec.metric} {r['averaged_scores']:.4f} | {r['seconds']:.1f}s")

        out = args.out or os.path.join(args.checkpoint, "eval_grid.json")
        _write(results, out, {
            "checkpoint": args.checkpoint,
            "task": args.task,
            "method": method,
            "elastic_args": meta.get("elastic_args"),
        })
        return

    attn_impl = args.attn_impl or meta.get("attn_impl") or "eager"
    model, _ = load_dod_checkpoint(
        args.checkpoint, spec.num_labels,
        kernel_ratio=args.kernel_ratio, attn_impl=attn_impl, fixed_width=None,
    )
    model.to(device)

    results = []
    for width in [int(w) for w in args.widths.split(",") if w.strip()]:
        set_fixed_width(model, width)
        metrics = evaluate(model, loader, spec.metric, device, bf16=args.bf16)
        metrics["width"] = width
        metrics["width_ratio"] = width / model.dod_state.head_dim
        results.append(metrics)
        print(f"width {width:3d} ({width / model.dod_state.head_dim:.3f}) | "
              f"{spec.metric} {metrics['averaged_scores']:.4f} | {metrics['seconds']:.1f}s")

    out = args.out or os.path.join(args.checkpoint, "eval_widths.json")
    _write(results, out, {
        "checkpoint": args.checkpoint,
        "task": args.task,
        "method": method,
        "posthoc_dod": args.posthoc_dod,
        "kernel_ratio": meta.get("kernel_ratio"),
    })


if __name__ == "__main__":
    main()
