import torch
import torch.nn as nn
import torch.nn.functional as F

from clipdod.attention import DODMultiheadAttention
from clipdod.width import DODWidth, TowerWidth


def manual_reference(attn, x, width, attn_mask=None):
    D = attn.embed_dim
    H = attn.num_heads
    hd = D // H
    idx = torch.cat([torch.arange(hd)[:width] + h * hd for h in range(H)])
    W, b = attn.in_proj_weight, attn.in_proj_bias
    q = F.linear(x, W[:D][idx], b[:D][idx])
    k = F.linear(x, W[D:2 * D][idx], b[D:2 * D][idx])
    v = F.linear(x, W[2 * D:][idx], b[2 * D:][idx])
    S, B, _ = x.shape
    q = q.reshape(S, B, H, width).permute(1, 2, 0, 3).reshape(B * H, S, width)
    k = k.reshape(S, B, H, width).permute(1, 2, 0, 3).reshape(B * H, S, width)
    v = v.reshape(S, B, H, width).permute(1, 2, 0, 3).reshape(B * H, S, width)
    scores = torch.bmm(q, k.transpose(1, 2)) * (hd ** -0.5)
    if attn_mask is not None:
        scores = scores + attn_mask
    p = torch.softmax(scores, dim=-1)
    out = torch.bmm(p, v).reshape(B, H, S, width).permute(2, 0, 1, 3).reshape(S, B, H * width)
    return F.linear(out, attn.out_proj.weight[:, idx], attn.out_proj.bias)


def main():
    torch.manual_seed(0)
    src = nn.MultiheadAttention(16, 4, batch_first=False)
    state = torch.randn(5, 2, 16)
    width = DODWidth(head_dim=4, kernel_ratio=0.5, fixed_width=2)
    dod = DODMultiheadAttention(src, TowerWidth(width, 4))
    dod.eval()
    mask = torch.triu(torch.full((5, 5), float("-inf")), diagonal=1)
    with torch.no_grad():
        out, _ = dod(state, state, state, need_weights=False, attn_mask=mask)
    ref = manual_reference(src, state, 2, mask)
    err = (out - ref).abs().max().item()
    assert err < 1e-6, err

    # full-width gather path must match the original module
    dod.tower.global_width.set_fixed_width(4)
    dod.force_gather = True
    with torch.no_grad():
        out_g, _ = dod(state, state, state, need_weights=False, attn_mask=mask)
        out_o, _ = src(state, state, state, need_weights=False, attn_mask=mask)
    assert (out_g - out_o).abs().max().item() < 1e-6

    # unused rows/columns receive zero gradient
    dod.force_gather = False
    dod.tower.global_width.set_fixed_width(2)
    dod.train()
    src.zero_grad()
    out, _ = dod(state, state, state, need_weights=False, attn_mask=mask)
    out.sum().backward()
    idx = tower_idx = torch.cat([torch.arange(2) + h * 4 for h in range(4)])
    mask_rows = torch.ones(3 * 16, dtype=torch.bool)
    mask_rows[idx] = False
    mask_rows[idx + 16] = False
    mask_rows[idx + 32] = False
    assert src.in_proj_weight.grad[mask_rows].abs().max().item() == 0.0
    mask_cols = torch.ones(16, dtype=torch.bool)
    mask_cols[idx] = False
    assert src.out_proj.weight.grad[:, mask_cols].abs().max().item() == 0.0
    print("test_attention_slicing OK", err)


if __name__ == "__main__":
    main()
