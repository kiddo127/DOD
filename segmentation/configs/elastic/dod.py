# DOD (Dimension-Ordered Dropout): sample the integer per-head width w uniformly in
# [core, head_dim] (core = head_dim*kernel_ratio = 4/32), couple the FFN hidden
# width (4*H*w) and the UPerNet decoder channels to w/head_dim, and keep the
# ORIGINAL head_dim**-0.5 attention scale.  FLOP-matched to the baseline.
_base_ = ['../swin_tiny_upernet_ade20k_512x512.py']

env_cfg = dict(cudnn_benchmark=False)

max_iters = 195500  # FLOP-matched to baseline 80k (cost 0.409x)
train_cfg = dict(type='IterBasedTrainLoop', max_iters=max_iters,
                 val_interval=19550)
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=500),
    dict(type='PolyLR', eta_min=0.0, power=0.9, begin=500, end=max_iters,
         by_epoch=False),
]
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=39100,
                    max_keep_ckpts=2, save_best='mIoU', rule='greater'))

elastic = dict(
    method='dod',
    kernel_ratio=0.125,
    head_dim=32,
    attn_scale='orig',
    dod_decoder=True,
    dod_ws=[4, 8, 12, 16, 20, 24, 28, 32],
    seed=42,
    aux_weight=0.4,
)


# order-only variance-sorted prefix init (build with tools/build_dod_init.py)
load_from = "pretrain/dod_sort_init.pth"
