# Plain full-width Swin-T + UPerNet baseline.  This run defines the training
# compute budget that every elastic method below is FLOP-matched to (80k iters
# at batch 16).
_base_ = ['../swin_tiny_upernet_ade20k_512x512.py']

env_cfg = dict(cudnn_benchmark=False)

max_iters = 80000
train_cfg = dict(type='IterBasedTrainLoop', max_iters=max_iters,
                 val_interval=8000)
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=500),
    dict(type='PolyLR', eta_min=0.0, power=0.9, begin=500, end=max_iters,
         by_epoch=False),
]
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=16000,
                    max_keep_ckpts=2, save_best='mIoU', rule='greater'))
