#!/usr/bin/env bash
# Compute the equal-FLOPs epoch budget for DOD and the five elastic methods.
#
# The reference is a full-width DeiT-Base trained for 300 epochs. The script
# writes epoch counts to budget_plan.json; the same numbers are used by
# scripts/run_equal_compute.sh.
#
#   bash scripts/budget.sh
#   MODEL=vit_base BASE_EPOCHS=300 PY=/path/to/python bash scripts/budget.sh
set -euo pipefail
cd "$(dirname "$0")/.."

PY=${PY:-python}
MODEL=${MODEL:-vit_base}
BASE_EPOCHS=${BASE_EPOCHS:-300}
OUT=${OUT:-budget_plan.json}

"$PY" -m elastic.budget \
    --model "$MODEL" \
    --base-method full \
    --base-epochs "$BASE_EPOCHS" \
    --iters 128 \
    --epoch-samples 16 \
    --kernel-ratio 0.25 \
    --json "$OUT"
