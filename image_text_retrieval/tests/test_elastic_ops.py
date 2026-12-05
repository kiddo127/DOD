import torch
import torch.nn as nn
import torch.nn.functional as F

from clipdod.elastic.configs import SubnetConfig, full_config
from clipdod.elastic.ops import (
    ElasticConv2d,
    ElasticEmbedding,
    ElasticLayerNorm,
    ElasticLinear,
    ElasticMultiheadAttention,
    ElasticState,
)


def manual_attention(src, state, x, cfg, mask):
    state.set(cfg)
    D = src.embed_dim
    H = src.num_heads
    hd0 = D // H
    c = state.hidden_width()
    hd = state.head_dim(0)
    W = src.in_proj_weight.view(3, H, hd0, D)[:, :, :hd, :c]
    b = src.in_proj_bias.view(3, H, hd0)[:, :, :hd]

    def proj(i):
        return F.linear(x, W[i].reshape(H * hd, c), b[i].reshape(-1))

    S, B, _ = x.shape
    q, k, v = proj(0), proj(1), proj(2)
    q = q.reshape(S, B, H, hd).permute(1, 2, 0, 3).reshape(B * H, S, hd)
    k = k.reshape(S, B, H, hd).permute(1, 2, 0, 3).reshape(B * H, S, hd)
    v = v.reshape(S, B, H, hd).permute(1, 2, 0, 3).reshape(B * H, S, hd)
    probs = torch.softmax(torch.bmm(q, k.transpose(1, 2)) * (hd ** -0.5) + mask, dim=-1)
    ctx = torch.bmm(probs, v).reshape(B, H, S, hd).permute(2, 0, 1, 3).reshape(S, B, H * hd)
    out_w = src.out_proj.weight.view(D, H, hd0)[:c, :, :hd].reshape(c, H * hd)
    return F.linear(ctx, out_w, src.out_proj.bias[:c])


def main():
    torch.manual_seed(0)
    D, H, FFN = 16, 4, 64
    state = ElasticState(D, H, FFN, num_layers=1)
    cfg = SubnetConfig(10 / D, 0.5, 0.5, "floor")
    state.set(cfg)
    assert state.hidden_width() == 10 and state.head_dim(0) == 2 and state.ffn_width(0) == 32

    src = nn.MultiheadAttention(D, H, batch_first=False)
    attn = ElasticMultiheadAttention(src, state, 0)
    x_sliced = torch.randn(5, 2, 10)
    x_full = torch.randn(5, 2, D)
    mask = torch.triu(torch.full((5, 5), float("-inf")), diagonal=1)
    with torch.no_grad():
        out, _ = attn(x_sliced, x_sliced, x_sliced, need_weights=False, attn_mask=mask)
    ref = manual_attention(src, state, x_sliced, cfg, mask)
    err = (out - ref).abs().max().item()
    assert err < 1e-6, err

    # full-width gather must equal the original module
    state.set(full_config())
    attn.force_gather = True
    with torch.no_grad():
        a, _ = attn(x_full, x_full, x_full, need_weights=False, attn_mask=mask)
        b, _ = src(x_full, x_full, x_full, need_weights=False, attn_mask=mask)
    assert (a - b).abs().max().item() < 1e-6
    attn.force_gather = False

    # unused rows/columns receive zero gradient
    state.set(cfg)
    attn.train()
    src.zero_grad()
    out, _ = attn(x_sliced, x_sliced, x_sliced, need_weights=False, attn_mask=mask)
    out.sum().backward()
    hd, c = state.head_dim(0), state.hidden_width()
    rows = torch.ones(3, H, D // H, D, dtype=torch.bool)
    rows[:, :, :hd, :c] = False
    grad_w = src.in_proj_weight.grad.view(3, H, D // H, D)
    assert grad_w[rows].abs().max().item() == 0.0
    cols = torch.ones(D, H, D // H, dtype=torch.bool)
    cols[:c, :, :hd] = False
    grad_o = src.out_proj.weight.grad.view(D, H, D // H)
    assert grad_o[cols].abs().max().item() == 0.0

    # FFN linear
    lin = nn.Linear(D, FFN)
    elin = ElasticLinear(lin, state, "ffn_in", 0)
    y = torch.randn(3, 10)
    with torch.no_grad():
        got = elin(y)
    ref = F.linear(y, lin.weight[:32, :10], lin.bias[:32])
    assert (got - ref).abs().max().item() < 1e-6

    # LayerNorm
    ln = nn.LayerNorm(D)
    eln = ElasticLayerNorm(ln, state)
    with torch.no_grad():
        got = eln(y)
    ref = F.layer_norm(y, (10,), ln.weight[:10], ln.bias[:10], ln.eps)
    assert (got - ref).abs().max().item() < 1e-6

    # Embedding
    emb = nn.Embedding(20, D)
    eemb = ElasticEmbedding(emb, state)
    ids = torch.randint(0, 20, (3, 7))
    with torch.no_grad():
        got = eemb(ids)
    ref = F.embedding(ids, emb.weight[:, :10], emb.padding_idx, emb.max_norm,
                      emb.norm_type, emb.scale_grad_by_freq, emb.sparse)
    assert (got - ref).abs().max().item() < 1e-6

    # Conv2d
    conv = nn.Conv2d(3, D, 4, 4)
    econv = ElasticConv2d(conv, state)
    im = torch.randn(2, 3, 8, 8)
    with torch.no_grad():
        got = econv(im)
    ref = F.conv2d(im, conv.weight[:10], conv.bias[:10], conv.stride, conv.padding,
                   conv.dilation, conv.groups)
    assert (got - ref).abs().max().item() < 1e-6
    print("test_elastic_ops OK", err)


if __name__ == "__main__":
    main()
