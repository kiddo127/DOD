# Elastic-width semantic segmentation (Swin-T + UPerNet on ADE20K)

**Dimension-Ordered Dropout (DOD)** and five elastic-width training methods on
`mmsegmentation` 1.x Swin-T + UPerNet, ADE20K 512×512 (150 classes, batch 16,
20,210 train / 2,000 val). The elastic forwards are installed in place, so the
`state_dict` stays identical to the plain baseline model.

## Methods (final configuration)

| method | subnets / step | elastic dims | loss |
| --- | --- | --- | --- |
| **DOD** | 1 (uniform) | per-head `w ~ U{core..32}`, FFN `4·H·w`, decoder `w/32` | CE (+aux) |
| SNN | all `{0.25,0.5,0.75,1.0}` | residual + head_dim + FFN + decoder | CE (+aux) |
| US-Net | sandwich `{1, w_min, 2 random}` | one mult everywhere | soft-CE from max |
| OFA | max, min, 2 per-layer random | MLP/head_dim per layer | CE + KL(T=4) |
| MatFormer | 1 random FFN scale | FFN hidden only | CE |
| FjORD | 1 random `p` | one mult everywhere, ceil | (1−λ)CE + λKL(T=4) |

**DOD (our method).** At each step a per-head truncation point `w` is sampled
uniformly from `{core, …, head_dim}` with `core = head_dim·kernel_ratio = 4`
(`head_dim=32`), and every head keeps the first `w` channels of its Q/K/V (and
the matching output-projection columns). The FFN hidden width (`4·H·w`) and the
UPerNet decoder channels (`w/head_dim` multiplier) follow the same retention
ratio; the residual stream stays full. Attention keeps the **full
`head_dim**-0.5` scale** at every width (`attn_scale='orig'`). Compact
subnetworks are obtained by retaining leading dimensions
(Dimension-Ordered Pruning, DOP). Full-width forward is bit-identical to the
baseline.

The five elastic methods rescale attention to the active head dim
(`attn_scale='rescale'`), matching the reference ports. In `SubnetConfig`,
`attn_scale` selects the convention.

> Implementation note: by default the dimensions are re-ordered once (order-only)
> by activation variance before training (`elastic/dod_init.py`, built with
> `tools/build_dod_init.py` into `pretrain/dod_sort_init.pth`) and loaded via
> `load_from` in every method config. This is an implementation detail, not part
> of DOD; disable by clearing `load_from`.

## Compute-matched training volume (FLOP-matched)

Each method's per-iteration training FLOPs (students fwd+bwd ≈ `3×` forward,
plus a no-grad teacher) is measured with `torch`'s `FlopCounterMode` at 512²
over the method's *training distribution* (`elastic/profile.py::method_cost`),
and the iteration count is scaled so total training compute equals the
full-width baseline's. `tools/profile_elastic.py` prints the matched counts.

Reference (80k baseline iters at batch 16): **DOD 195.5k, SNN 42k, US-Net 40k,
OFA 36k, MatFormer 82.5k, FjORD 112k**. These are the `max_iters` in
`configs/elastic/*.py`. (The profiler's default `--baseline-iters 20000` is the
1× reference; the released runs are 4× that.)

## Setup

```bash
export ADE20K_ROOT=/path/to/ADEChallengeData2016     # images/ + annotations/
export SWIN_PRETRAIN=pretrain/swin_tiny_patch4_window7_224.pth
# IN-1k Swin-T from timm -> mmseg 1.x naming
python tools/convert_timm_swin.py swin_tiny_patch4_window7_224.safetensors "$SWIN_PRETRAIN"
```

## Training & evaluation

`cudnn_benchmark` is disabled for the elastic runs (random subnet shapes make
autotune re-benchmark every iteration).

```bash
# plain full-width baseline (defines the compute budget)
python tools/train.py configs/elastic/baseline.py --work-dir work_dirs/baseline

# any elastic method (DOD / snn / usnet / ofa / matformer / fjord)
python tools/train_elastic.py configs/elastic/dod.py --work-dir work_dirs/dod

# sweep every subnet: mIoU / params / MACs -> eval_subnets.json
python tools/eval_elastic.py configs/elastic/dod.py work_dirs/dod/best_mIoU.pth \
    --work-dir work_dirs/dod

# recompute FLOP-matched iteration counts
python tools/profile_elastic.py
```

By default the method configs load the order-only sorted init via `load_from`.
Build it once:

```bash
python tools/build_dod_init.py --config configs/elastic/dod.py \
    --out pretrain/dod_sort_init.pth --crops 96 --heldout 16
python tools/train_elastic.py configs/elastic/dod.py --work-dir work_dirs/dod
```

The elastic checkpoint also loads into the plain `tools/test.py` at full width,
and `tools/eval_elastic.py --recal-batches N` re-calibrates BN for untrained
probe widths (discrete-width methods).

## Layout

```
configs/swin_tiny_upernet_ade20k_512x512.py   baseline dataset/model/runner
configs/elastic/{baseline,dod,snn,usnet,ofa,matformer,fjord}.py
elastic/context.py, subnets.py                width context + per-method sampling
elastic/swin.py, decoder.py                   in-place elastic forwards
elastic/loops.py, losses.py                   elastic train step + distillation
elastic/profile.py                            active params + FLOP compute matching
elastic/dod_init.py                           order-only variance-sorted prefix init
tools/{train,train_elastic,test,eval_elastic,profile_elastic}.py
tools/{convert_timm_swin,build_dod_init,fast_loss,resume_utils}.py
elastic/smoke_test.py                         equivalence / shapes / grads / ckpt checks
```

## Environment

`pip install -r requirements.txt` (mmsegmentation 1.2.2, mmengine, mmcv built
for your torch). Only the pure-python `point_sample` from mmcv is needed.
Python 3.9 / torch 2.1 was used originally.
