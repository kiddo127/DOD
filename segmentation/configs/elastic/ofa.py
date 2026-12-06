# OFA: internal width only (MLP hidden + per-head head_dim, per layer).
# Progressive lower-bound shrink + KD from the full-width subnet.
# Variance-sorted prefix init; FLOP-matched to the baseline.
_base_ = ['../swin_tiny_upernet_ade20k_512x512.py']

env_cfg = dict(cudnn_benchmark=False)

max_iters = 36000  # FLOP-matched to baseline 80k
train_cfg = dict(type='IterBasedTrainLoop', max_iters=max_iters,
                 val_interval=3600)
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=500),
    dict(type='PolyLR', eta_min=0.0, power=0.9, begin=500, end=max_iters,
         by_epoch=False),
]
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=7200,
                    max_keep_ckpts=2, save_best='mIoU', rule='greater'))

elastic = dict(
    method='ofa',
    widths=[0.25, 0.5, 0.75, 1.0],
    w_min=0.25,
    num_sample=4,
    prog_iters=5400,
    kd_ratio=1.0,
    kd_t=4.0,
    seed=42,
    aux_weight=0.4,
)


# order-only variance-sorted prefix init (build with tools/build_dod_init.py)
load_from = "pretrain/dod_sort_init.pth"
