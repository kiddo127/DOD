# Dimension-Ordered Dropout: Scalable Vision Transformers

This repository contains the training and evaluation code for **Dimension-Ordered
Dropout (DOD)** and five elastic-width training baselines (SNN, US-Net, OFA,
MatFormer, Fjord) on ImageNet-1k.

DOD trains a single Vision Transformer supernet whose subnetworks are **nested
prefixes** of the attention head dimensions and MLP hidden dimensions. A
contiguous truncation is sampled uniformly at every forward pass, so one trained
model yields a family of subnetworks that span a wide range of parameter and
compute budgets without fine-tuning.

Paper: *Dimension-Ordered Dropout: Shaping Knowledge Density for Scalable Vision
Transformers*. Code: https://github.com/kiddo127/DOD

## Pretrained checkpoints

We provide the DOD models trained with core ratio **1/4** for DeiT-Base,
DeiT-Small and DeiT-Tiny:

> https://drive.google.com/drive/folders/1iyuK2YC5oN6mgNhIYvG28YGQTWvFoFW3

Load a checkpoint with `main_dod.py --eval --resume <checkpoint.pth>` or run the
nested-subnetwork sweep with `eval_dod_subnets.py`.

## Repository layout

```
.
├── main_dod.py             # train/evaluate DOD
├── models_dod.py           # DOD Vision Transformer
├── eval_dod_subnets.py     # sweep the nested prefix subnetworks
├── main_elastic.py         # train/evaluate the five elastic-width baselines
├── elastic/
│   ├── model.py            # shared elastic DeiT supernet
│   ├── ops.py              # width-switchable ViT primitives
│   ├── subnets.py          # per-method subnet sampling strategies
│   ├── train.py            # elastic training / evaluation loops
│   └── budget.py           # equal-training-FLOPs epoch planner
├── arg_parser.py           # shared command-line arguments
├── datasets.py             # ImageNet-1k and the stock DeiT transforms
├── engine.py               # DOD training / evaluation loops
├── samplers.py             # repeated-augmentation sampler
├── utils.py                # distributed / logging helpers
└── scripts/
    ├── budget.sh           # measure FLOPs and compute epoch budgets
    ├── train_dod.sh
    ├── run_equal_compute.sh
    ├── eval_dod.sh
    └── eval_elastic.sh
```

## Installation

```bash
pip install -r requirements.txt
```

The code uses `torch.nn.functional.scaled_dot_product_attention` and
`torch.utils.flop_counter`, so PyTorch 2.0 or newer is required.

## Data

The datasets use the standard `ImageFolder` layout:

```
<DATA>/
├── train/
│   ├── n01440764/...
│   └── ...
└── val/
    ├── n01440764/...
    └── ...
```

Training uses the official DeiT recipe: random-resized-crop, horizontal flip,
timm RandAugment, mixup/cutmix, label smoothing, random erasing and the standard
resize/center-crop evaluation.

## Equal training compute

Comparing elastic-width methods by epoch count is not fair: methods forward a
different number of subnetworks per optimizer step, and subnets have different
widths. We therefore compare at **equal total forward+backward FLOPs**.

The reference budget is a **full-width DeiT-Base trained for 300 epochs**.
`elastic/budget.py` measures the forward+backward FLOPs of one optimizer step
for every method with `torch.utils.flop_counter.FlopCounterMode`, then sets

```
epochs = 300 * FLOPs_per_step(full-width DeiT-B) / FLOPs_per_step(method)
```

The resulting budgets on DeiT-Base. Timings and GPU hours are measured on an
RTX 5090 with batch size 256 (5,004 steps per epoch):

| Method | Epochs | Time / step | GPU hours | Peak memory |
|---|---:|---:|---:|---:|
| SNN | 158 | 0.566 s | 124.3 | 18.1 GiB |
| US-Net | 149 | 0.589 s | 122.0 | 18.3 GiB |
| OFA | 120 | 0.718 s | 119.8 | 18.5 GiB |
| Fjord | 419 | 0.240 s | 140.0 | 19.0 GiB |
| MatFormer | 431 | 0.201 s | 120.4 | 18.7 GiB |
| **DOD (core ratio 1/4)** | **477** | **0.191 s** | **126.4** | **18.7 GiB** |

Epoch counts for the five baselines are the budgets used in the paper
(Table VIII). The DOD row is the core-ratio-1/4 budget recomputed from its
measured per-step FLOPs (132.0 GFLOPs, 62.8% of full width); its time and GPU
hours are measured directly with the released code on an RTX 5090 (batch 256).
The reference budget itself is a full-width DeiT-B trained for 300 epochs.

`scripts/budget.sh` re-measures per-step FLOPs on your own hardware and derives
the epoch counts above (within rounding).

The epoch counts are also used by `scripts/train_dod.sh` and
`scripts/run_equal_compute.sh`; OFA's progressive shrinking occupies the first
1/6 of its training (`--prog-epochs round(epochs / 6)`).

## Methods

All elastic baselines share one supernet (`elastic/model.py`) and differ only in
the subnets sampled per step and the auxiliary losses.

| Method | What is trained | Main flags |
|---|---|---|
| **DOD** | one ordered-prefix width sampled uniformly per forward | `--core-ratio` |
| **SNN** | a fixed set of global widths every step | `--widths` |
| **US-Net** | sandwich: max + min + random widths, in-place distillation | `--w-min --num-sample` |
| **OFA** | progressive shrinking, per-layer elastic widths, KD | `--w-min --prog-epochs` |
| **MatFormer** | one nested FFN width per step | `--matformer-scales` |
| **Fjord** | ordered dropout width, self-distillation | `--fjord-p --fjord-substeps` |

DOD keeps the residual-stream width, the number of heads and the attention scale
(`head_dim ** -0.5`) fixed; only the ordered prefix of each head and the
matching MLP hidden block are truncated.

## Training

### DOD

```bash
DATA=/path/to/imagenet bash scripts/train_dod.sh
```

Defaults: DeiT-Base, core ratio 1/4, 477 epochs, batch size 256, AdamW with
`lr = 5e-4 * batch / 512`, 5-epoch linear warm-up, cosine decay to `1e-5`,
weight decay 0.05, no distillation. To train Small or Tiny use
`MODEL=vit_small` / `MODEL=vit_tiny`.

### Elastic-width baselines

```bash
DATA=/path/to/imagenet GPUS="0 1 2" bash scripts/run_equal_compute.sh
```

Each method runs with the epoch budget from the table above. The subnet sweep is
evaluated at the final epoch (`--eval-subnets`).

## Evaluation

Full-width accuracy and the nested prefix sweep of a DOD checkpoint:

```bash
CKPT=output/dod_vit_base/best_checkpoint.pth \
DATA=/path/to/imagenet bash scripts/eval_dod.sh
```

Full-width accuracy and the subnet sweep of an elastic baseline:

```bash
CKPT=output/snn_vit_base/best_checkpoint.pth METHOD=snn \
DATA=/path/to/imagenet bash scripts/eval_elastic.sh
```

## Citation

```bibtex
@article{li2026dod,
  title  = {Dimension-Ordered Dropout: Shaping Knowledge Density for
            Scalable Vision Transformers},
  author = {Li, Longhua and Cao, Jiaxuan and Qi, Lei and Geng, Xin and Tian, Qi},
  year   = {2026}
}
```

## Acknowledgement

The training infrastructure is adapted from the official
[DeiT](https://github.com/facebookresearch/deit) repository (Apache 2.0). The
elastic-width baselines follow SNN, US-Net, OFA, MatFormer and Fjord.
