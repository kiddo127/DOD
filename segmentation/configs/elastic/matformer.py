# MatFormer (original semantics): the nested scales act on the Swin FFN hidden
# width only; attention, the residual stream and the whole UPerNet decoder stay
# at full width (matformer_decoder=False).
# Variance-sorted prefix init; FLOP-matched to the baseline.
_base_ = ['../swin_tiny_upernet_ade20k_512x512.py']

env_cfg = dict(cudnn_benchmark=False)

max_iters = 82500  # FLOP-matched to baseline 80k (cost 0.968x)
train_cfg = dict(type='IterBasedTrainLoop', max_iters=max_iters,
                 val_interval=8250)
param_scheduler = [
    dict(type='LinearLR', start_factor=1e-6, by_epoch=False, begin=0, end=500),
    dict(type='PolyLR', eta_min=0.0, power=0.9, begin=500, end=max_iters,
         by_epoch=False),
]
default_hooks = dict(
    checkpoint=dict(type='CheckpointHook', by_epoch=False, interval=16500,
                    max_keep_ckpts=2, save_best='mIoU', rule='greater'))

elastic = dict(
    method='matformer',
    matformer_scales=[0.125, 0.25, 0.5, 1.0],
    matformer_decoder=False,
    seed=42,
    aux_weight=0.4,
)


# order-only variance-sorted prefix init (build with tools/build_dod_init.py)
load_from = "pretrain/dod_sort_init.pth"
