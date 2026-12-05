#!/usr/bin/env bash
# Evaluate a DOD checkpoint: full-width accuracy and the nested prefix sweep.
#
#   CKPT=output/dod_vit_base/best_checkpoint.pth DATA=/path/to/imagenet bash scripts/eval_dod.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
DATA=${DATA:?set DATA to the ImageNet root containing train/ and val/}
MODEL=${MODEL:-vit_base}
CKPT=${CKPT:?set CKPT to a DOD checkpoint}
KERNEL_RATIO=${KERNEL_RATIO:-0.25}
BATCH=${BATCH:-256}
OUT=${OUT:-$(dirname "$CKPT")/dod_subnets.json}

CUDA_VISIBLE_DEVICES="${GPUS:-0}" "$PY" main_dod.py \
    --eval --model "$MODEL" --data-path "$DATA" --data-set IMNET \
    --resume "$CKPT" --kernel_ratio "$KERNEL_RATIO" \
    --batch-size "$BATCH" --num_workers 16

CUDA_VISIBLE_DEVICES="${GPUS:-0}" "$PY" eval_dod_subnets.py \
    --ckpt "$CKPT" --model "$MODEL" --kernel-ratio "$KERNEL_RATIO" \
    --data-path "$DATA" --out "$OUT" \
    --batch-size "$BATCH" --workers 16
