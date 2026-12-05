"""Single-GPU speed patches for mmseg training (numerically equivalent).

mmseg computes cross entropy as
    F.cross_entropy(pred, label, reduction='none').mean()
which materialises a full HxW per-pixel loss map (2.5 GB per head at
batch 16, 512x512) and launches extra kernels.  With the default settings
(class_weight=None, weight=None, reduction='mean', avg_non_ignore=False)
the value equals
    F.cross_entropy(pred, label, reduction='sum') / label.numel()
so we use that form instead.

`accuracy` is only used for logging, so it is recomputed every
`acc_every` iterations instead of every iteration (it costs a top-k over
150 classes on a 512x512 map for every head).

Install before building the model: install().
"""
import torch
import torch.nn.functional as F


def install(acc_every: int = 10):
    import mmseg.models.decode_heads.decode_head as decode_head_mod
    import mmseg.models.losses.cross_entropy_loss as ce_mod

    orig_cross_entropy = ce_mod.cross_entropy
    orig_accuracy = decode_head_mod.accuracy

    def fast_cross_entropy(pred,
                           label,
                           weight=None,
                           class_weight=None,
                           reduction='mean',
                           avg_factor=None,
                           ignore_index=-100,
                           avg_non_ignore=False,
                           **kwargs):
        if (weight is None and class_weight is None and reduction == 'mean'
                and avg_factor is None and not avg_non_ignore):
            loss = F.cross_entropy(
                pred, label, reduction='sum', ignore_index=ignore_index)
            return loss / label.numel()
        return orig_cross_entropy(
            pred,
            label,
            weight=weight,
            class_weight=class_weight,
            reduction=reduction,
            avg_factor=avg_factor,
            ignore_index=ignore_index,
            avg_non_ignore=avg_non_ignore,
            **kwargs)

    ce_mod.cross_entropy = fast_cross_entropy

    # H2D copies are blocking by default; with pin_memory=True in the
    # dataloader, non_blocking=True hides the transfer behind compute.
    from mmengine.model import BaseDataPreprocessor
    orig_dp_init = BaseDataPreprocessor.__init__

    def dp_init(self, *args, **kwargs):
        kwargs['non_blocking'] = True
        orig_dp_init(self, *args, **kwargs)

    BaseDataPreprocessor.__init__ = dp_init

    state = {'call': 0, 'acc': torch.tensor(0.)}

    def periodic_accuracy(pred, target, topk=1, thresh=None,
                          ignore_index=None):
        state['call'] += 1
        if state['call'] % acc_every == 1 or pred.size(0) == 0:
            state['acc'] = orig_accuracy(pred, target, topk, thresh,
                                         ignore_index)
        return state['acc']

    decode_head_mod.accuracy = periodic_accuracy
