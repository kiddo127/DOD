"""Elastic forwards for the UPerNet / FCN decode heads.

The decoder input channel count follows the backbone automatically (it is read
from the incoming tensor), while the decoder's own channel widths are scaled by
``ctx.decoder_mult``.  ``conv_seg`` only slices its *input* channels so the
150-way class output is unchanged.
"""
import types

import torch.nn as nn
import torch.nn.functional as F

from .context import get_ctx, width_of

__all__ = ["patch_decoder_heads"]


def _elastic_conv_forward(self, x):
    ctx = get_ctx()
    in_c = x.shape[1]
    out_c = width_of(self.out_channels, ctx.decoder_mult, ctx.round_mode)
    return F.conv2d(
        x,
        self.weight[:out_c, :in_c],
        self.bias[:out_c] if self.bias is not None else None,
        self.stride,
        self.padding,
        self.dilation,
        self.groups)


def _elastic_conv_in_only_forward(self, x):
    in_c = x.shape[1]
    return F.conv2d(
        x,
        self.weight[:, :in_c],
        self.bias,
        self.stride,
        self.padding,
        self.dilation,
        self.groups)


def _elastic_bn_forward(self, x):
    c = x.shape[1]
    if c == self.num_features:
        return type(self).forward(self, x)

    momentum = self.momentum
    if momentum is None:
        eaf = 0.0
    else:
        eaf = momentum
    if self.training and self.track_running_stats:
        if self.num_batches_tracked is not None:
            self.num_batches_tracked += 1
            if momentum is None:
                eaf = 1.0 / float(self.num_batches_tracked)
    training = self.training or not self.track_running_stats
    return F.batch_norm(
        x,
        self.running_mean[:c] if self.running_mean is not None else None,
        self.running_var[:c] if self.running_var is not None else None,
        self.weight[:c] if self.weight is not None else None,
        self.bias[:c] if self.bias is not None else None,
        training,
        eaf,
        self.eps)


def _patch_head(head, tag):
    conv_seg = getattr(head, 'conv_seg', None)
    modules = dict(head.named_modules())
    n_conv = n_bn = 0
    for name, module in list(modules.items()):
        if isinstance(module, nn.Conv2d):
            if module is conv_seg:
                module.forward = types.MethodType(
                    _elastic_conv_in_only_forward, module)
            else:
                module.forward = types.MethodType(_elastic_conv_forward,
                                                  module)
            n_conv += 1
        elif isinstance(module, nn.modules.batchnorm._BatchNorm):
            module.forward = types.MethodType(_elastic_bn_forward, module)
            n_bn += 1
    return {'conv': n_conv, 'bn': n_bn, 'tag': tag}


def patch_decoder_heads(model):
    info = {}
    if getattr(model, 'decode_head', None) is not None:
        info['decode_head'] = _patch_head(model.decode_head, 'decode')
    if getattr(model, 'auxiliary_head', None) is not None:
        info['auxiliary_head'] = _patch_head(model.auxiliary_head, 'aux')
    return info
