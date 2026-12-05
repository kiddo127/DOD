# Elastic-width language understanding (RoBERTa-base on GLUE)

**Dimension-Ordered Dropout (DOD)** and five elastic-width training methods on
`roberta-base`, evaluated on GLUE. All modules are patched in place, so every
checkpoint keeps the exact HuggingFace `state_dict` layout and a plain
`AutoModelForSequenceClassification` can load a full-width DOD checkpoint.

## DOD (our method)

At every training step one truncation point is sampled and shared by **all 12
layers**:

```
leaf    = max(1, int(head_dim * (1 - kernel_ratio)))
core    = head_dim - leaf                     # kernel_ratio is the core ratio r = core/head_dim
width   = core + U{0, ..., leaf}              # uniform per-head dimension prefix
```

with `kernel_ratio=0.25` → `width ∈ [16, 64]`. Slicing per layer:

| component | sliced dimension |
| --- | --- |
| `query/key/value` | per-head prefix `width` of the 64 output channels (same mask all heads) |
| `attention.output.dense` | input columns selected by the same mask |
| `intermediate.dense` | output rows `[:4·H·width]` |
| `output.dense` | input columns `[:4·H·width]` |

The residual stream, LayerNorm, embeddings, pooler and classifier are
untouched. Attention keeps the **original `head_dim**-0.5` scale** at every
width. Training uses full-size parameters with dense (zero-in-unused) gradients,
so AdamW decay still touches unused weights — matching the DeiT DOD. A
full-width subnet is used every `--full-anchor-every` steps (default 4), which
matters on small tasks. Compact subnetworks are obtained by retaining leading
dimensions (Dimension-Ordered Pruning, DOP) — no fine-tuning.

The five elastic methods (in contrast) also make the residual stream elastic and
recompute the attention scale from the **active** head dim. See `dod/elastic/`.

> Implementation note: the pretrained model can optionally be re-ordered once
> before training (`dod/nested_init.py`, `scripts/build_nested_init.py`), which
> sorts dimensions by activation statistics and refits the coupled projection
> so every prefix width better reproduces the full-width output (enabled with
> `--nested-init`). This is an initialization detail, not part of DOD; without
> the flag training starts from `roberta-base`.

## Compute-matched training volume

Methods are compared at equal **training MACs**, anchored to the baseline-10-epoch
run = `1.0×` (forward MACs at `S=128` per optimizer step, teachers included).
Matched epochs for the 4-task comparison:

| method | subnets/step | cost vs baseline | matched epochs (1×) |
| --- | --- | --- | --- |
| baseline | 1 | 1.00× | 10 |
| DOD (`kr=.25`, anchor K=4) | 1 | ≈0.63× | 14 |
| SNN | 4 | 1.89× | 5 |
| US-Net | 4 | 1.96× | 5 |
| OFA | 2.8 | 2.35× | 4 |
| MatFormer | 1 | 0.66× | 15 |
| FjORD | 1 (+teacher) | 1.25× | 8 |

The full-width baseline is the reference; `--full-anchor-every` is essential
for small tasks (e.g. RTE).

## Recipe

AdamW lr 1e-5, linear decay, weight decay 0.01, grad clip 1.0, batch 32,
max_len 128, fp32, seed 42, sequential 90/10 train/dev split, official
validation as the test set (mnli: matched). `--pad dynamic --bucket` is the
recommended speed setting; it does not change per-example computation.

```bash
export CUDA_VISIBLE_DEVICES=0
python tests/smoke_test.py --device cuda
python tests/elastic_smoke_test.py --device cuda

# ordered init per task
python scripts/build_nested_init.py --task stsb --out-dir outs/nested_init/stsb/init

# DOD (uniform width, fixed scale) with the ordered init
python train_glue.py --method dod --task stsb --nested-init auto \
    --pad dynamic --bucket --out-dir outs/dod/stsb

# one of the five elastic methods
python train_glue.py --method snn --task stsb --pad dynamic --bucket \
    --out-dir outs/snn/stsb

# full-width + truncated-width sweep
python eval_glue.py --checkpoint outs/dod/stsb/best --task stsb \
    --widths 64,56,48,40,32,24,16
```

`dod/model.py` offers two equivalent layouts: the reference HF head-major
layout (`index_select`) and `hub` (dim-major `d*H+h`, contiguous `narrow`,
~30% faster; checkpoints are converted back to HF on save). Default is `hub`.

## Data

GLUE is read from the local `datasets` cache (`HF_DATASETS_OFFLINE=1`). See
`dod/data.py` for the per-task keys/splits.

## Layout

```
dod/width.py, linear.py, attention.py, model.py   DOD width state, slicing, patch/ckpt
dod/engine.py, data.py, metrics.py                train/eval loops, GLUE, metrics
dod/nested_init.py                                ordered (rank + refit) initialization
dod/elastic/                                      SNN / US-Net / OFA / MatFormer / FjORD
train_glue.py, eval_glue.py                       entry points
scripts/build_nested_init.py                      build the ordered init checkpoint
tests/                                            DOD, elastic, nested-init checks
```

## Environment

`pip install -r requirements.txt`. GLUE is read offline from a local cache;
`roberta-base` must be available locally (`local_files_only=True`).
