#!/usr/bin/env bash
# Train the five elastic-width baselines at an equal training-FLOPs budget.
#
# Epoch counts match a full-width DeiT-Base trained for 300 epochs (see
# README and scripts/budget.sh). At most one process per GPU is launched.
#
#   bash scripts/run_equal_compute.sh
#   DATA=/path/to/imagenet GPUS="0 1 2" PY=/path/to/python bash scripts/run_equal_compute.sh
#   METHODS="snn ofa" bash scripts/run_equal_compute.sh
#   EPOCHS_SNN=170 bash scripts/run_equal_compute.sh   # override one budget
set -uo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
DATA=${DATA:?set DATA to the ImageNet root containing train/ and val/}
OUT=${OUT:-output}
MODEL=${MODEL:-vit_base}
BATCH=${BATCH:-256}
GPUS=${GPUS:-"0"}
SEED=${SEED:-0}
EVAL_PERIOD=${EVAL_PERIOD:-10}
METHODS=${METHODS:-"snn usnet ofa matformer fjord"}

# Equal-FLOPs epochs for a full-width DeiT-Base x 300 epochs.
EPOCHS_SNN=${EPOCHS_SNN:-158}
EPOCHS_USNET=${EPOCHS_USNET:-149}
EPOCHS_OFA=${EPOCHS_OFA:-120}
EPOCHS_MATFORMER=${EPOCHS_MATFORMER:-431}
EPOCHS_FJORD=${EPOCHS_FJORD:-419}

WIDTHS=${WIDTHS:-0.25,0.5,0.75,1.0}
W_MIN=${W_MIN:-0.25}
NUM_SAMPLE=${NUM_SAMPLE:-4}
SCALES=${SCALES:-0.125,0.25,0.5,1.0}
FJORD_P=${FJORD_P:-0.2,0.4,0.6,0.8,1.0}
FJORD_SUBSTEPS=${FJORD_SUBSTEPS:-2}

workers_for() {
  case "$1" in
    fjord|matformer) echo 32 ;;
    ofa) echo 20 ;;
    *) echo 14 ;;
  esac
}

epochs_for() {
  local var="EPOCHS_$(echo "$1" | tr '[:lower:]' '[:upper:]')"
  echo "${!var}"
}

launch() {
  local method=$1 gpu=$2
  local epochs outdir
  epochs=$(epochs_for "$method")
  outdir="$OUT/${method}_${MODEL}"
  mkdir -p "$outdir"
  echo "[launch] $method on GPU $gpu for $epochs epochs"
  local margs=()
  case "$method" in
    snn)       margs=(--widths "$WIDTHS") ;;
    usnet)     margs=(--w-min "$W_MIN" --num-sample "$NUM_SAMPLE") ;;
    matformer) margs=(--matformer-scales "$SCALES") ;;
    fjord)     margs=(--fjord-p "$FJORD_P" --fjord-substeps "$FJORD_SUBSTEPS") ;;
    ofa)       margs=(--widths "$WIDTHS" --w-min "$W_MIN" --prog-epochs "$((epochs / 6))") ;;
    *) echo "[error] unknown method $method"; return 1 ;;
  esac
  CUDA_VISIBLE_DEVICES="$gpu" "$PY" main_elastic.py \
      --elastic-method "$method" --model "$MODEL" \
      --data-path "$DATA" --data-set IMNET \
      --batch-size "$BATCH" --epochs "$epochs" --warmup-epochs 5 \
      --eval_period "$EVAL_PERIOD" --seed "$SEED" \
      --num_workers "$(workers_for "$method")" --eval-subnets \
      "${margs[@]}" \
      --output_dir "$outdir" > "$outdir/train.log" 2>&1
  echo "[done] $method (rc=$?)"
}

read -ra gpus <<< "$GPUS"
read -ra methods <<< "$METHODS"
ngpu=${#gpus[@]}

i=0
while (( i < ${#methods[@]} )); do
  batch=("${methods[@]:i:ngpu}")
  for j in "${!batch[@]}"; do
    launch "${batch[$j]}" "${gpus[$j]}" &
  done
  wait
  i=$(( i + ngpu ))
done
echo "[done] all methods finished"
