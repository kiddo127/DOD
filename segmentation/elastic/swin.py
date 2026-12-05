"""Elastic forwards for the mmseg 1.x Swin Transformer backbone.

Each function replaces the ``forward`` of an existing module in place, so the
parameter names, shapes and ``state_dict`` are identical to the baseline model.
At full width every override degenerates to the original computation.
"""
import types

import torch
import torch.nn.functional as F

from .context import block_head_mult, block_mlp_mult, stage_dim, width_of

__all__ = ["patch_swin_backbone"]

_TWO_PI = 2.0


# --------------------------------------------------------------- LayerNorm
def _elastic_layer_norm_forward(self, x):
    c = x.shape[-1]
    if self.weight is None:
        return F.layer_norm(x, (c,), None, None, self.eps)
    return F.layer_norm(x, (c,), self.weight[:c], self.bias[:c], self.eps)


def _patch_layer_norm(module):
    module.forward = types.MethodType(_elastic_layer_norm_forward, module)


# ------------------------------------------------------------------- PatchEmbed
def _patch_embed_forward(self, x):
    if self.adap_padding:
        x = self.adap_padding(x)
    c = stage_dim(self.projection.out_channels, 0)
    proj = self.projection
    x = F.conv2d(
        x,
        proj.weight[:c],
        proj.bias[:c] if proj.bias is not None else None,
        stride=proj.stride,
        padding=proj.padding,
        dilation=proj.dilation,
        groups=proj.groups)
    out_size = (x.shape[2], x.shape[3])
    x = x.flatten(2).transpose(1, 2)
    if self.norm is not None:
        x = self.norm(x)
    return x, out_size


# ------------------------------------------------------------------ PatchMerging
def _patch_merging_forward(self, x, input_size):
    B, L, C = x.shape
    H, W = input_size
    a_next = stage_dim(self.out_channels, self._next_stage_idx)

    x = x.view(B, H, W, C).permute(0, 3, 1, 2)
    if self.adap_padding:
        x = self.adap_padding(x)
        H, W = x.shape[-2:]
    x = self.sampler(x)

    out_h = (H + 2 * self.sampler.padding[0] - self.sampler.dilation[0] *
             (self.sampler.kernel_size[0] - 1) -
             1) // self.sampler.stride[0] + 1
    out_w = (W + 2 * self.sampler.padding[1] - self.sampler.dilation[1] *
             (self.sampler.kernel_size[1] - 1) -
             1) // self.sampler.stride[1] + 1
    output_size = (out_h, out_w)

    x = x.transpose(1, 2)  # B, H/2*W/2, 4C
    if self.norm is not None:
        x = self.norm(x)  # patched LN slices to 4*C
    c4 = x.shape[-1]
    w = self.reduction.weight[:a_next, :c4]
    b = (self.reduction.bias[:a_next]
         if self.reduction.bias is not None else None)
    x = F.linear(x, w, b)
    return x, output_size


# ---------------------------------------------------------------- WindowMSA
def _window_msa_forward(self, x, mask=None):
    B, N, C = x.shape
    H = self.num_heads
    hd0 = self.embed_dims // H
    hd = width_of(hd0, block_head_mult(self._block_idx), _round_mode())

    w = self.qkv.weight.reshape(3, H, hd0, self.embed_dims)[:, :, :hd, :C]
    w = w.reshape(3 * H * hd, C)
    if self.qkv.bias is not None:
        b = self.qkv.bias.reshape(3, H, hd0)[:, :, :hd].reshape(3 * H * hd)
    else:
        b = None
    qkv = F.linear(x, w, b).reshape(B, N, 3, H, hd).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]

    # mmseg freezes self.scale at init from the max head dim.  DOD keeps that
    # original scale even for sliced head dims; the elastic-width methods
    # rescale to the active head dim.
    if _attn_scale() == "orig":
        scale = self.scale
    else:
        scale = self.scale * (hd0 / hd)**0.5
    q = q * scale
    attn = q @ k.transpose(-2, -1)

    relative_position_bias = self.relative_position_bias_table[
        self.relative_position_index.view(-1)].view(
            self.window_size[0] * self.window_size[1],
            self.window_size[0] * self.window_size[1], -1)
    relative_position_bias = relative_position_bias.permute(
        2, 0, 1).contiguous()
    attn = attn + relative_position_bias.unsqueeze(0)

    if mask is not None:
        nW = mask.shape[0]
        attn = attn.view(B // nW, nW, H, N, N) + mask.unsqueeze(1).unsqueeze(0)
        attn = attn.view(-1, H, N, N)
    attn = self.softmax(attn)
    attn = self.attn_drop(attn)

    x = (attn @ v).transpose(1, 2).reshape(B, N, H * hd)
    pw = self.proj.weight.reshape(self.embed_dims, H, hd0)[:C, :, :hd]
    pw = pw.reshape(C, H * hd)
    pb = self.proj.bias[:C] if self.proj.bias is not None else None
    x = F.linear(x, pw, pb)
    x = self.proj_drop(x)
    return x


def _round_mode():
    from .context import get_ctx
    return get_ctx().round_mode


def _attn_scale():
    from .context import get_ctx
    return get_ctx().attn_scale


# --------------------------------------------------------------------- FFN
def _ffn_fc1_forward(self, x):
    h = width_of(self.out_features, block_mlp_mult(self._block_idx),
                 _round_mode())
    c = x.shape[-1]
    return F.linear(x, self.weight[:h, :c],
                    self.bias[:h] if self.bias is not None else None)


def _ffn_fc2_forward(self, x):
    a = stage_dim(self.out_features, self._stage_idx)
    h = x.shape[-1]
    return F.linear(x, self.weight[:a, :h],
                    self.bias[:a] if self.bias is not None else None)


# ------------------------------------------------------------- SwinTransformer
def _swin_forward(self, x):
    x, hw_shape = self.patch_embed(x)
    if self.use_abs_pos_embed:
        x = x + self.absolute_pos_embed
    x = self.drop_after_pos(x)

    outs = []
    for i, stage in enumerate(self.stages):
        x, hw_shape, out, out_hw_shape = stage(x, hw_shape)
        if i in self.out_indices:
            out = getattr(self, f'norm{i}')(out)
            c = out.shape[-1]
            out = out.view(-1, *out_hw_shape, c).permute(0, 3, 1, 2)
            outs.append(out.contiguous())
    return outs


def patch_swin_backbone(backbone):
    """Patch a built ``SwinTransformer`` in place; returns block bookkeeping."""
    from mmseg.models.backbones.swin import SwinTransformer
    assert isinstance(backbone, SwinTransformer), type(backbone)

    _patch_layer_norm(backbone.patch_embed.norm)
    backbone.patch_embed.forward = types.MethodType(_patch_embed_forward,
                                                    backbone.patch_embed)

    n_stages = len(backbone.stages)
    block_idx = 0
    for i, stage in enumerate(backbone.stages):
        for block in stage.blocks:
            _patch_layer_norm(block.norm1)
            _patch_layer_norm(block.norm2)
            w_msa = block.attn.w_msa
            w_msa._stage_idx = i
            w_msa._block_idx = block_idx
            w_msa.forward = types.MethodType(_window_msa_forward, w_msa)

            fc1 = block.ffn.layers[0][0]
            fc2 = block.ffn.layers[1]
            fc1._stage_idx = i
            fc1._block_idx = block_idx
            fc2._stage_idx = i
            fc2._block_idx = block_idx
            fc1.forward = types.MethodType(_ffn_fc1_forward, fc1)
            fc2.forward = types.MethodType(_ffn_fc2_forward, fc2)
            block_idx += 1

        if stage.downsample is not None:
            ds = stage.downsample
            ds._stage_idx = i
            ds._next_stage_idx = i + 1
            _patch_layer_norm(ds.norm)
            ds.forward = types.MethodType(_patch_merging_forward, ds)

    for i in range(n_stages):
        _patch_layer_norm(getattr(backbone, f'norm{i}'))

    backbone.forward = types.MethodType(_swin_forward, backbone)
    return {
        'num_blocks': block_idx,
        'num_stages': n_stages,
        'stage_dims': list(backbone.num_features),
        'stage_depths': [len(stage.blocks) for stage in backbone.stages],
    }
