"""Convert a timm Swin(-V1) checkpoint to mmseg 1.x SwinTransformer naming.

timm keys                           mmseg 1.x keys
patch_embed.proj.*                  patch_embed.projection.*
layers.i.blocks.j.attn.*            stages.i.blocks.j.attn.w_msa.*
layers.i.blocks.j.mlp.fc1.*         stages.i.blocks.j.ffn.layers.0.0.*
layers.i.blocks.j.mlp.fc2.*         stages.i.blocks.j.ffn.layers.1.*
layers.i.downsample.*               stages.i.downsample.*

Dropped: classification head, final norm, absolute_pos_embed,
         attn_mask and relative_position_index buffers.

Usage:
  python tools/convert_timm_swin.py IN.safetensors OUT.pth
"""
import sys

import torch


def convert_key(k):
    if k.startswith('patch_embed.proj.'):
        return 'patch_embed.projection.' + k[len('patch_embed.proj.'):]
    if k.startswith('patch_embed.norm.'):
        return k
    if k.startswith('layers.'):
        parts = k.split('.', 3)
        i, kind = parts[1], parts[2]
        if kind == 'blocks':
            j, sub = parts[3].split('.', 1)
            if sub.startswith('attn.'):
                sub = 'attn.w_msa.' + sub[len('attn.'):]
            elif sub.startswith('mlp.fc1.'):
                sub = 'ffn.layers.0.0.' + sub[len('mlp.fc1.'):]
            elif sub.startswith('mlp.fc2.'):
                sub = 'ffn.layers.1.' + sub[len('mlp.fc2.'):]
            elif not sub.startswith(('norm1.', 'norm2.')):
                return None
            return f'stages.{i}.blocks.{j}.{sub}'
        # timm merges at the *input* of stage i+1, mmseg stores the merge
        # that *exits* stage i -> same operation, index shifted by one.
        if kind == 'downsample' and parts[3].startswith(('norm.', 'reduction.')):
            return f'stages.{int(i) - 1}.downsample.{parts[3]}'
        return None
    return None


def remap_patch_merging(t):
    """timm PatchMerging is spatial-major ((dh,dw) outer, channels inner),
    mmseg's nn.Unfold is channel-major (channel outer, (kh,kw) inner, row-major
    over the 2x2 kernel).  Reorder the 4*C input dimension accordingly."""
    c = t.shape[-1] // 4 if t.dim() > 1 else t.shape[0] // 4
    if t.dim() == 1:
        return t.reshape(4, c)[[0, 2, 1, 3], :].transpose(0, 1).reshape(
            4 * c).contiguous()
    return t.reshape(t.shape[0], 4, c)[:, [0, 2, 1, 3], :].transpose(
        1, 2).reshape(t.shape[0], 4 * c).contiguous()


def main(src, dst):
    from safetensors.torch import load_file
    sd = load_file(src)
    out, dropped = {}, []
    for k, v in sd.items():
        nk = convert_key(k)
        if nk is None or 'attn_mask' in k or 'relative_position_index' in k:
            dropped.append(k)
            continue
        if '.downsample.norm.' in nk or '.downsample.reduction.' in nk:
            v = remap_patch_merging(v)
        out[nk] = v
    torch.save(out, dst)
    print(f'saved {len(out)} tensors to {dst}; dropped {len(dropped)} keys')
    print('dropped sample:', dropped[:5])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
