#!/usr/bin/env bash
# Train DOD on ImageNet-1k with the equal-FLOPs budget.
#
# The default 477 epochs match a full-width DeiT-Base trained for 300 epochs
# (core ratio 1/4, one prefix subnet per step). See README.
#
#   bash scripts/train_dod.sh
#   DATA=/path/to/imagenet GPUS=0,1 NPROC=2 PY=/path/to/python bash scripts/train_dod.sh
#   MODEL=vit_small KERNEL_RATIO=0.25 EPOCHS=477 bash scripts/train_dod.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
DATA=${DATA:?set DATA to the ImageNet root containing train/ and val/}
OUT=${OUT:-output}
MODEL=${MODEL:-vit_base}
KERNEL_RATIO=${KERNEL_RATIO:-0.25}
EPOCHS=${EPOCHS:-477}
BATCH=${BATCH:-256}
GPUS=${GPUS:-0}
NPROC=${NPROC:-1}
SEED=${SEED:-0}
EVAL_PERIOD=${EVAL_PERIOD:-10}
PORT=${PORT:-29501}

mkdir -p "$OUT"
common=(main_dod.py
  --model "$MODEL" \
  --data-path "$DATA" --data-set IMNET \
  --kernel_ratio "$KERNEL_RATIO" --pretrained \
  --batch-size "$BATCH" --epochs "$EPOCHS" --warmup-epochs 5 \
  --lr 5e-4 --min-lr 1e-5 --eval_period "$EVAL_PERIOD" --seed "$SEED" \
  --num_workers 32 --output_dir "$OUT/dod_${MODEL}")

if (( NPROC > 1 )); then
  CUDA_VISIBLE_DEVICES="$GPUS" "$PY" -m torch.distributed.run \
      --nproc_per_node "$NPROC" --master_port "$PORT" \
      "${common[@]}"
else
  CUDA_VISIBLE_DEVICES="$GPUS" "$PY" "${common[@]}"
fi
