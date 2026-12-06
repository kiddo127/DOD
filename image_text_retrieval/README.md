# Elastic-width image–text retrieval (OpenCLIP ViT-B/16)

Bidirectional image–text retrieval on Flickr30K and COCO-2014 (Karpathy
splits) with **Dimension-Ordered Dropout (DOD)** and five elastic-width
training methods. Both CLIP towers are patched in place, so every checkpoint
keeps the exact `state_dict` layout of a plain OpenCLIP model.

## Methods

| method | subnets / step | widths | rounding | loss |
| --- | --- | --- | --- | --- |
| **DOD** | 1 (uniform) | per-head `width ~ U{core..64}`; FFN = `4·H·width` | — | CLIP contrastive |
| SNN | all `{0.25,0.5,0.75,1.0}` | one mult for residual + head_dim + FFN | floor | contrastive per subnet |
| US-Net | sandwich `{1, w_min, 2 random}` | one mult everywhere | make_div(8) | max: contrastive; others: soft-CE from max |
| OFA | max, min, 2 per-layer random | embed fixed, head_dim/FFN per layer | make_div(8) | max: contrastive; others: + KL(T=4) |
| MatFormer | 1 random FFN scale | FFN hidden only | floor | contrastive |
| FjORD | 1 random `p` | one mult everywhere | ceil | (1−λ)·contrastive + λ·KL(T=4), λ=0.5 |

**DOD (our method).** At each training step a per-head truncation point is
sampled uniformly from `{core, …, head_dim}`, and every head keeps the first
`width` channels of its Q/K/V (and the matching columns of the output
projection). `kernel_ratio` is the *core ratio* `r = core/head_dim`; with
`kernel_ratio=0.125` this gives `width ∈ [8, 64]`. The FFN hidden width follows
the same retention ratio (`4·heads·width`), one width is shared by the vision
and text towers, and the attention keeps the **full `head_dim**-0.5` scale**
unchanged at every width. No full-width anchor is used by default
(`--anchor-every 0`). Compact subnetworks are obtained by retaining leading
dimensions (Dimension-Ordered Pruning, DOP) — no fine-tuning. Full-width
forward is bit-identical to plain CLIP. The reference runs train for 30
full-width-equivalent (FWE) epochs on COCO-2014 (DOD per-step cost ≈0.565×
→ 53 epochs).

The five elastic methods (in contrast) also make the residual stream elastic
and recompute the attention scale from the **active** head dim (`hd**-0.5`).
See `clipdod/elastic/`.

> Implementation note: by default the pretrained dimensions are re-ordered once
> by activation variance before training (`scripts/sort_clip_dims.py`;
> auto-loaded from `outs/nested_init/<dataset>/sorted_state.pt`). This is an
> order-only, function-preserving detail, not part of DOD. Disable with
> `--no-init-state`.

## Compute-matched training volume

All methods are compared at equal *training* compute rather than equal epochs.
`scripts/compute_budget.py` estimates total training GMACs per method
(`3×` forward for each trainable subnet, `+1×` for a no-grad teacher) using
the deterministic sampler, then solves for the epoch/step count that matches
the full-width baseline's budget.

Reference: one image (197 tokens) + one text (77 tokens), full ViT-B/16 =
**20.54 GMACs/forward** (`clipdod/macs.py`). On Flickr30K the matched budget is
the original OFA 10-epoch total (≈327.5k GMACs); COCO-2014 uses 3× that
(≈1,621.5k GMACs). Example matched epochs (Flickr30K): baseline 24, DOD 33,
SNN 13, US-Net 12, OFA 9, MatFormer 36, FjORD 33.

## Data

Set `CLIP_DOD_DATA_ROOT` (dataset root containing `index.json` and `images/`)
and `CLIP_DOD_WEIGHTS` (path to the OpenAI `ViT-B-16.pt` JIT checkpoint).

```bash
export CLIP_DOD_DATA_ROOT=data/flickr30k
export CLIP_DOD_WEIGHTS=checkpoints/ViT-B-16.pt
python scripts/data/download_flickr30k.py --root "$CLIP_DOD_DATA_ROOT"
python scripts/data/prepare_flickr30k.py  --root "$CLIP_DOD_DATA_ROOT"
# COCO-2014: scripts/data/download_coco2014.sh, then prepare_coco2014.py
```

Flickr30K Karpathy split: train 29,000 / val 1,014 / test 1,000 (5 captions
each). COCO-2014 (Yerevann Karpathy metadata + COCO-2017 image shards): train
112,318 / val 4,948 / test 5,000.

## Training & evaluation

```bash
export PYTHONPATH=.

# ordered init (default; auto-loaded by train as outs/nested_init/<dataset>/sorted_state.pt)
python scripts/sort_clip_dims.py --num-images 512 \
    --output outs/nested_init/coco2014/sorted_state.pt

# baseline / DOD (DOD defaults: kernel_ratio=0.125, no anchor, sorted init auto)
python -m clipdod.train --method baseline --output-dir outs/baseline
python -m clipdod.train --method dod --epochs 53 --output-dir outs/dod

# one of the five elastic methods
python -m clipdod.elastic.train --method snn \
    --init-state outs/nested_init/coco2014/sorted_state.pt --output-dir outs/snn

# truncated-width (DOP) / subnet sweep (writes JSON + CSV)
python -m clipdod.evaluate --method dod --checkpoint outs/dod/best.pt \
    --widths 64,56,48,40,32,24,16 --output outs/dod/eval.json

# compute budget / matched epochs
python scripts/compute_budget.py
```

Checkpoints land in `<output-dir>/{best,last}.pt`; `metrics.jsonl`,
`summary.json`, `dod_config.json` / `elastic_config.json` record the run.
`best.pt` is selected by validation rsum and used for the final test.

## Layout

```
clipdod/width.py, linear.py, attention.py, model.py   DOD width state + slicing + patch/ckpt
clipdod/train.py, evaluate.py, retrieval.py, data.py  entry points, metrics, datasets
clipdod/macs.py                                       analytic GMACs (compute matching)
clipdod/elastic/                                      SNN / US-Net / OFA / MatFormer / FjORD
scripts/sort_clip_dims.py                             ordered (variance) initialization
scripts/compute_budget.py                             total-training-MACs budget & matched epochs
scripts/data/                                         Flickr30K / COCO-2014 download+prep
tests/                                                equivalence, slicing, elastic, data checks
```

## Environment

`pip install -r requirements.txt` (notably `open_clip_torch==2.20.0`). The
scripted runs use fp32, seed 42, AdamW lr 1e-5, cosine + warmup. Peak memory at
batch 128 is ≈25.6 GB.
