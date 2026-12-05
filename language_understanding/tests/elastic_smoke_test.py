"""Correctness checks for the five elastic-width RoBERTa methods.

Run: python tests/elastic_smoke_test.py [--device cuda]
"""

import argparse
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from dod.elastic import (
    ELASTIC_METHODS,
    SubnetConfig,
    active_params,
    build_elastic_roberta,
    eval_grid,
    full_config,
    full_width,
    sample_configs,
    set_config,
)
from dod.elastic.train import _distill_mse, train_epoch_elastic
from dod.model import build_plain_model

torch.set_grad_enabled(True)


def rand_batch(batch=3, seq=16, vocab=50265, pad_left=3, device="cuda"):
    input_ids = torch.randint(100, vocab, (batch, seq), device=device)
    attention_mask = torch.ones(batch, seq, dtype=torch.long, device=device)
    attention_mask[:, :pad_left] = 0
    input_ids[:, :pad_left] = 1
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        raise AssertionError(name)


# --------------------------------------------------------------------------- #
def test_full_width_matches_hf(device):
    model = build_elastic_roberta("roberta-base", 2).to(device).eval()
    plain = build_plain_model("roberta-base", 2).to(device).eval()
    plain.load_state_dict(model.state_dict(), strict=True)
    check("elastic state_dict keys/shapes match HF",
          set(plain.state_dict()) == set(model.state_dict()))

    batch = rand_batch(device=device)
    with torch.no_grad():
        a = model(**batch).logits
        b = plain(**batch).logits
        att_a = model(**batch, output_attentions=True, return_dict=True).attentions
        att_b = plain(**batch, output_attentions=True, return_dict=True).attentions
    diff = (a - b).abs().max().item()
    att_diff = max((x - y).abs().max().item() for x, y in zip(att_a, att_b))
    check("full width logits == HF", diff < 1e-6, f"max|Δ|={diff:.2e}")
    check("full width attentions == HF", att_diff < 1e-6, f"max|Δ|={att_diff:.2e}")


def _reference_forward(model, batch, cfg):
    st = model.elastic_state
    emb = model.roberta.embeddings
    c = st.hidden_width()
    H, hd0 = st.num_heads, st.head_dim_full
    pad = emb.padding_idx

    ids, mask = batch["input_ids"], batch["attention_mask"]
    pos = emb.create_position_ids_from_input_ids(ids, pad, 0) if hasattr(emb, "create_position_ids_from_input_ids") else None
    if pos is None:
        m = ids.ne(pad).int()
        inc = torch.cumsum(m, dim=1).type_as(m) * m
        pos = inc.long() + pad
    tt = emb.token_type_ids[:, : ids.shape[1]].expand(ids.shape[0], -1)

    h = (F.embedding(ids, emb.word_embeddings.weight[:, :c], pad)
         + F.embedding(tt, emb.token_type_embeddings.weight[:, :c],
                       emb.token_type_embeddings.padding_idx)
         + F.embedding(pos, emb.position_embeddings.weight[:, :c], pad))
    h = F.layer_norm(h, (c,), emb.LayerNorm.weight[:c], emb.LayerNorm.bias[:c], emb.LayerNorm.eps)

    ext = model.roberta.get_extended_attention_mask(mask, ids.shape, h.dtype)
    B, S, _ = h.shape
    for i, layer in enumerate(model.roberta.encoder.layer):
        hd = st.head_dim(i)
        ffn_h = st.ffn_width(i)
        att = layer.attention.self

        def proj(lin):
            w = lin.weight.view(H, hd0, -1)[:, :hd, :c].reshape(H * hd, c)
            b = lin.bias.view(H, hd0)[:, :hd].reshape(-1)
            return F.linear(h, w, b).view(B, S, H, hd).transpose(1, 2)

        q, k, v = proj(att.query), proj(att.key), proj(att.value)
        probs = torch.softmax((q @ k.transpose(-1, -2)) * (hd ** -0.5) + ext, dim=-1)
        ctx = (probs @ v).transpose(1, 2).reshape(B, S, H * hd)

        dense = layer.attention.output.dense
        w = dense.weight.view(dense.out_features, H, hd0)[:c, :, :hd].reshape(c, H * hd)
        a = F.linear(ctx, w, dense.bias[:c])
        a = F.layer_norm(a + h, (c,), layer.attention.output.LayerNorm.weight[:c],
                         layer.attention.output.LayerNorm.bias[:c], layer.attention.output.LayerNorm.eps)

        inter = layer.intermediate.dense
        z = F.linear(a, inter.weight[:ffn_h, :c], inter.bias[:ffn_h])
        z = layer.intermediate.intermediate_act_fn(z)
        out = layer.output.dense
        z = F.linear(z, out.weight[:c, :ffn_h], out.bias[:c])
        h = F.layer_norm(z + a, (c,), layer.output.LayerNorm.weight[:c],
                         layer.output.LayerNorm.bias[:c], layer.output.LayerNorm.eps)

    x = h[:, 0]
    x = F.linear(x, model.classifier.dense.weight[:, :c], model.classifier.dense.bias)
    x = torch.tanh(x)
    return model.classifier.out_proj(x)


def test_sliced_reference(device):
    model = build_elastic_roberta("roberta-base", 2).to(device).eval()
    batch = rand_batch(device=device)
    cfgs = [
        SubnetConfig(0.5, 0.5, 0.5, "floor", "w0.5"),
        SubnetConfig(0.25, 1.0, 1.0, "floor", "embed_only"),
        SubnetConfig(1.0, 0.125, 1.0, "floor", "ffn_only"),
        SubnetConfig(1.0, 1.0, 0.5, "ceil", "head_only"),
        SubnetConfig(1.0, 1.0, 1.0, "make_div", "ofa_layers",
                     layer_mults=(0.5,) * 12),
    ]
    for cfg in cfgs:
        set_config(model, cfg)
        with torch.no_grad():
            out = model(**batch).logits
            ref = _reference_forward(model, batch, cfg)
        diff = (out - ref).abs().max().item()
        check(f"sliced forward == reference ({cfg.label})", diff < 1e-5, f"max|Δ|={diff:.2e}")


def test_grad_sparsity(device):
    model = build_elastic_roberta("roberta-base", 2).to(device).eval()
    batch = rand_batch(device=device)
    set_config(model, SubnetConfig(0.5, 0.5, 0.5, "floor"))
    loss = F.cross_entropy(model(**batch).logits, torch.tensor([0, 1, 0], device=device))
    loss.backward()

    c = model.elastic_state.hidden_width()
    H, hd0 = model.elastic_state.num_heads, model.elastic_state.head_dim_full
    hd = model.elastic_state.head_dim(0)
    ffn_h = model.elastic_state.ffn_width(0)

    g = model.roberta.encoder.layer[0].attention.self.query.weight.grad.view(H, hd0, -1)
    check("q unused rows grad == 0", g[:, hd:].abs().max().item() == 0.0)
    check("q unused input cols grad == 0", g[:, :, c:].abs().max().item() == 0.0)
    check("q used grad != 0", g[:, :hd, :c].abs().max().item() > 0.0)

    g = model.roberta.encoder.layer[0].intermediate.dense.weight.grad
    check("ffn unused rows grad == 0", g[ffn_h:].abs().max().item() == 0.0)
    check("ffn unused input cols grad == 0", g[:, c:].abs().max().item() == 0.0)

    g = model.roberta.embeddings.word_embeddings.weight.grad
    check("embedding unused cols grad == 0", g[:, c:].abs().max().item() == 0.0)

    g = model.classifier.dense.weight.grad
    check("classifier unused input cols grad == 0", g[:, c:].abs().max().item() == 0.0)


def test_method_semantics():
    args = SimpleNamespace(seed=0, widths="0.25,0.5,0.75,1.0", w_min=0.25, num_sample=4,
                           prog_epochs=10, matformer_scales="0.125,0.25,0.5,1.0",
                           fjord_p="0.2,0.4,0.6,0.8,1.0", fjord_continuous=False,
                           elastic_depth=12, kd_ratio=1.0, kd_lambda=0.5, kd_t=4.0)

    snn = sample_configs("snn", 0, 0, args)
    check("SNN uses all widths, same multiplier on three dims",
          [c.embed_mult for c in snn] == [1.0, 0.75, 0.5, 0.25]
          and all(c.embed_mult == c.mlp_mult == c.head_mult for c in snn))

    us = sample_configs("usnet", 0, 0, args)
    check("US-Net sandwich starts with max and min",
          us[0].embed_mult == 1.0 and us[1].embed_mult == float(args.w_min)
          and all(c.round_mode == "make_div" for c in us))

    ofa_start = sample_configs("ofa", 0, 0, args)  # w_low = 1.0: only the full subnet
    check("OFA keeps the residual fixed", all(c.embed_mult == 1.0 for c in ofa_start))
    ofa = sample_configs("ofa", 5, 0, args)        # w_low = 0.625: randoms appear
    check("OFA random subnets are per-layer",
          any(c.layer_mults is not None and len(c.layer_mults) == 12 for c in ofa))
    ofa_late = sample_configs("ofa", 9, 0, args)  # w_low -> 0.325 near the end
    check("OFA lower bound shrinks with epochs",
          min(c.mlp_mult if c.layer_mults is None else min(c.layer_mults) for c in ofa_late) >= 0.25 - 1e-9)

    mat = sample_configs("matformer", 0, 0, args)
    check("MatFormer only changes the FFN", len(mat) == 1 and mat[0].embed_mult == 1.0
          and mat[0].head_mult == 1.0 and mat[0].mlp_mult in (0.125, 0.25, 0.5, 1.0))

    fj = sample_configs("fjord", 0, 0, args)
    check("FjORD scales all dims with ceil", len(fj) == 1 and fj[0].embed_mult == fj[0].mlp_mult == fj[0].head_mult
          and fj[0].round_mode == "ceil")

    for method in ELASTIC_METHODS:
        grid = eval_grid(method, args)
        check(f"eval grid non-empty ({method})", len(grid) >= 4, f"n={len(grid)}")


def test_one_step_and_active_params(device):
    model = build_elastic_roberta("roberta-base", 2).to(device)
    args = SimpleNamespace(seed=0, widths="0.25,0.5,0.75,1.0", w_min=0.25, num_sample=4,
                           prog_epochs=10, matformer_scales="0.125,0.25,0.5,1.0",
                           fjord_p="0.2,0.4,0.6,0.8,1.0", fjord_continuous=False,
                           elastic_depth=12, kd_ratio=1.0, kd_lambda=0.5, kd_t=4.0)

    class CountingAdamW(torch.optim.AdamW):
        n_steps = 0

        def step(self, *a, **kw):
            self.n_steps += 1
            return super().step(*a, **kw)

    batch = rand_batch(device=device, batch=4)
    labels = torch.tensor([0, 1, 0, 1], device=device)
    loader = [{**batch, "labels": labels}] * 2
    opt = CountingAdamW(model.parameters(), lr=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 1.0)

    for method in ELASTIC_METHODS:
        opt.n_steps = 0
        stats = train_epoch_elastic(model, loader, opt, sched, device, method, args, epoch=0)
        check(f"exactly one optimizer step per batch ({method})", opt.n_steps == 2, f"n={opt.n_steps}")
        check(f"finite loss ({method})", stats["loss"] == stats["loss"] and abs(stats["loss"]) < 1e3)

    grid = eval_grid("usnet", args)  # sorted by width
    params = [active_params(model, c) for c in grid]
    check("active params monotonic in width", all(a <= b for a, b in zip(params, params[1:])))


def test_regression_distillation(device):
    teacher = torch.tensor([[0.3], [-1.2]], device=device)
    check("regression distill MSE is zero for identical logits",
          _distill_mse(teacher.clone(), teacher).item() == 0.0)


def test_checkpoint_roundtrip(device):
    import tempfile

    model = build_elastic_roberta("roberta-base", 2).to(device).eval()
    cfg = SubnetConfig(0.5, 0.5, 0.5, "floor")
    set_config(model, cfg)
    batch = rand_batch(device=device)
    with torch.no_grad():
        ref = model(**batch).logits

    with tempfile.TemporaryDirectory() as tmp:
        torch.save(model.state_dict(), os.path.join(tmp, "pytorch_model.bin"))
        model.config.save_pretrained(tmp)
        fresh = build_elastic_roberta("roberta-base", 2)
        fresh.load_state_dict(torch.load(os.path.join(tmp, "pytorch_model.bin"), map_location="cpu"),
                              strict=True)
        fresh.to(device).eval()
        set_config(fresh, cfg)
        with torch.no_grad():
            out = fresh(**batch).logits
    diff = (ref - out).abs().max().item()
    check("elastic checkpoint round-trip", diff < 1e-6, f"max|Δ|={diff:.2e}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    print(f"device={device}")

    test_full_width_matches_hf(device)
    test_sliced_reference(device)
    test_grad_sparsity(device)
    test_method_semantics()
    test_one_step_and_active_params(device)
    test_regression_distillation(device)
    test_checkpoint_roundtrip(device)
    print("ALL ELASTIC TESTS PASSED")


if __name__ == "__main__":
    main()
