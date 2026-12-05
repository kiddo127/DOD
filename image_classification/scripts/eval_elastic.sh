#!/usr/bin/env bash
# Evaluate an elastic-width checkpoint: full-width accuracy and the subnet sweep.
#
#   CKPT=output/snn_vit_base/best_checkpoint.pth METHOD=snn DATA=/path/to/imagenet bash scripts/eval_elastic.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
DATA=${DATA:?set DATA to the ImageNet root containing train/ and val/}
MODEL=${MODEL:-vit_base}
METHOD=${METHOD:?set METHOD to snn|usnet|ofa|matformer|fjord}
CKPT=${CKPT:?set CKPT to an elastic checkpoint}
BATCH=${BATCH:-256}
OUT=${OUT:-$(dirname "$CKPT")}

CUDA_VISIBLE_DEVICES="${GPUS:-0}" "$PY" main_elastic.py \
    --eval --elastic-method "$METHOD" --model "$MODEL" \
    --data-path "$DATA" --data-set IMNET \
    --resume "$CKPT" --batch-size "$BATCH" --num_workers 16 \
    --eval-subnets --output_dir "$OUT"
