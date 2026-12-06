# Slimmable Networks (SNN): per iteration every discrete width gets its own
# forward/backward, one optimizer step.  All elastic dims share the width.
# Variance-sorted prefix init; FLOP-matched to the baseline.
_base_ = ['../swin_tiny_upernet_ade20k_512x512.py']

env_cfg = dict(cudnn_benchmark=False)

max_iters = 42000  # FLOP-matched to baseline 80k
train_cfg = dict(type='IterBasedTrainLoop', max_iters=max_iters,
                 val_interval=4200)
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=500),
    dict(type='PolyLR', eta_min=0.0, power=0.9, begin=500, end=max_iters,
         by_epoch=False),
]
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=8400,
                    max_keep_ckpts=2, save_best='mIoU', rule='greater'))

elastic = dict(
    method='snn',
    widths=[0.25, 0.5, 0.75, 1.0],
    seed=42,
    aux_weight=0.4,
)


# order-only variance-sorted prefix init (build with tools/build_dod_init.py)
load_from = "pretrain/dod_sort_init.pth"
