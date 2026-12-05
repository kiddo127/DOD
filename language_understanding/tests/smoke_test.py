"""Numerical / gradient / optimizer equivalence checks for DOD-RoBERTa.

Run: python tests/smoke_test.py [--device cuda]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.nn.functional as F

from dod.data import PadCollator
from dod.model import (
    build_dod_model,
    build_plain_model,
    load_dod_checkpoint,
    permute_state_dict,
    save_checkpoint,
)
from dod.width import DODWidthState

torch.set_grad_enabled(True)


def rand_batch(batch=3, seq=16, vocab=50265, pad_left=3, device="cuda"):
    input_ids = torch.randint(100, vocab, (batch, seq), device=device)
    attention_mask = torch.ones(batch, seq, dtype=torch.long, device=device)
    attention_mask[:, :pad_left] = 0
    input_ids[:, :pad_left] = 1
    # make lengths differ between rows for mask realism
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        raise AssertionError(name)


# --------------------------------------------------------------------------- #
def test_full_width_matches_hf(device):
    dod = build_dod_model("roberta-base", 2, kernel_ratio=0.25, seed=0).to(device).eval()
    plain = build_plain_model("roberta-base", 2).to(device).eval()
    plain.load_state_dict(dod.state_dict(), strict=True)

    batch = rand_batch(device=device)
    with torch.no_grad():
        out_dod = dod(**batch).logits
        out_plain = plain(**batch).logits
        att_dod = dod(**batch, output_attentions=True, return_dict=True).attentions
        att_plain = plain(**batch, output_attentions=True, return_dict=True).attentions
    diff = (out_dod - out_plain).abs().max().item()
    att_diff = max((a - b).abs().max().item() for a, b in zip(att_dod, att_plain))
    check("full-width logits == HF", diff < 1e-6, f"max|Δ|={diff:.2e}")
    check("full-width attentions == HF", att_diff < 1e-6, f"max|Δ|={att_diff:.2e}")


# --------------------------------------------------------------------------- #
def manual_reference_forward(model, batch, width):
    """Independent re-implementation of the DOD sliced forward (eval mode)."""
    emb = model.roberta.embeddings
    hidden = emb(input_ids=batch["input_ids"])
    ext_mask = model.roberta.get_extended_attention_mask(
        batch["attention_mask"], batch["input_ids"].shape, hidden.dtype
    )

    H = model.config.num_attention_heads
    hd = model.config.hidden_size // H
    point = width * H * 4
    scale = hd ** -0.5

    for layer in model.roberta.encoder.layer:
        attn = layer.attention.self
        B, S, _ = hidden.shape

        def project(lin):
            w = lin.weight.view(H, hd, -1)[:, :width].reshape(H * width, -1)
            b = lin.bias.view(H, hd)[:, :width].reshape(-1)
            return F.linear(hidden, w, b).view(B, S, H, width).transpose(1, 2)

        q, k, v = project(attn.query), project(attn.key), project(attn.value)
        scores = (q @ k.transpose(-1, -2)) * scale + ext_mask
        probs = torch.softmax(scores, dim=-1)
        ctx = (probs @ v).transpose(1, 2).reshape(B, S, H * width)

        dense = layer.attention.output.dense
        w = dense.weight.view(-1, H, hd)[:, :, :width].reshape(dense.weight.shape[0], H * width)
        a = F.linear(ctx, w, dense.bias)
        a = layer.attention.output.LayerNorm(a + hidden)

        inter = layer.intermediate.dense
        h = F.linear(a, inter.weight[:point], inter.bias[:point])
        h = layer.intermediate.intermediate_act_fn(h)
        out = layer.output.dense
        h = F.linear(h, out.weight[:, :point], out.bias)
        hidden = layer.output.LayerNorm(h + a)

    # RoBERTa-base has no final LayerNorm; the classification head reads the
    # CLS token of the last hidden state directly.
    return model.classifier(hidden)


def test_fixed_width_reference(device):
    model = build_dod_model("roberta-base", 2, kernel_ratio=0.25, seed=0).to(device).eval()
    batch = rand_batch(device=device)
    for width in (64, 48, 32, 16):
        model.dod_state.fixed_width = width
        with torch.no_grad():
            out = model(**batch).logits
            ref = manual_reference_forward(model, batch, width)
        diff = (out - ref).abs().max().item()
        check(f"fixed-width {width} == manual reference", diff < 1e-5, f"max|Δ|={diff:.2e}")


# --------------------------------------------------------------------------- #
def test_grad_sparsity(device):
    width = 48
    model = build_dod_model("roberta-base", 2, kernel_ratio=0.25, seed=0,
                            fixed_width=width).to(device).eval()
    batch = rand_batch(device=device)
    labels = torch.tensor([0, 1, 0], device=device)
    loss = F.cross_entropy(model(**batch).logits, labels)
    loss.backward()

    H = model.config.num_attention_heads
    hd = model.config.hidden_size // H
    point = width * H * 4

    for i, layer in enumerate(model.roberta.encoder.layer):
        for name in ("query", "key", "value"):
            lin = getattr(layer.attention.self, name)
            g = lin.weight.grad.view(H, hd, -1)
            unused = g[:, width:].abs().max().item()
            used = g[:, :width].abs().max().item()
            check(f"L{i} {name} unused grad == 0", unused == 0.0, f"max={unused:.2e}")
            check(f"L{i} {name} used grad != 0", used > 0.0, f"max={used:.2e}")

        g = layer.attention.output.dense.weight.grad.view(-1, H, hd)
        check(f"L{i} attn_out unused grad == 0", g[:, :, width:].abs().max().item() == 0.0)
        check(f"L{i} attn_out used grad != 0", g[:, :, :width].abs().max().item() > 0.0)

        g = layer.intermediate.dense.weight.grad
        check(f"L{i} ffn_in unused grad == 0", g[point:].abs().max().item() == 0.0)
        check(f"L{i} ffn_in used grad != 0", g[:point].abs().max().item() > 0.0)

        g = layer.output.dense.weight.grad
        check(f"L{i} ffn_out unused grad == 0", g[:, point:].abs().max().item() == 0.0)
        check(f"L{i} ffn_out used grad != 0", g[:, :point].abs().max().item() > 0.0)


def test_adamw_decay(device):
    width = 48
    model = build_dod_model("roberta-base", 2, kernel_ratio=0.25, seed=0,
                            fixed_width=width).to(device).eval()
    batch = rand_batch(device=device)
    labels = torch.tensor([0, 1, 0], device=device)
    layer = model.roberta.encoder.layer[0]
    before = layer.intermediate.dense.weight.detach().clone()

    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.1)
    loss = F.cross_entropy(model(**batch).logits, labels)
    loss.backward()
    opt.step()

    after = layer.intermediate.dense.weight.detach()
    point = width * model.config.num_attention_heads * 4
    expected = before[point:] * (1 - 1e-3 * 0.1)
    diff = (after[point:] - expected).abs().max().item()
    check("AdamW decays unused ffn rows like dense-zero grads", diff < 1e-7, f"max|Δ|={diff:.2e}")


# --------------------------------------------------------------------------- #
def test_sdpa_vs_eager(device):
    model = build_dod_model("roberta-base", 2, kernel_ratio=0.25, seed=0,
                            fixed_width=40).to(device).eval()
    batch = rand_batch(device=device)
    with torch.no_grad():
        model.dod_state.attn_impl = "eager"
        out_eager = model(**batch).logits
        model.dod_state.attn_impl = "sdpa"
        out_sdpa = model(**batch).logits
    diff = (out_eager - out_sdpa).abs().max().item()
    check("SDPA == eager (fp32, width 40)", diff < 1e-5, f"max|Δ|={diff:.2e}")


def test_hub_layout(device):
    """The pre-permuted 'hub' layout must be function-equivalent to head-major."""
    ref = build_dod_model("roberta-base", 2, kernel_ratio=0.25, seed=0).to(device).eval()
    hub = build_dod_model("roberta-base", 2, kernel_ratio=0.25, seed=0, layout="hub").to(device).eval()
    hub.load_state_dict(permute_state_dict(ref.state_dict(), ref.config), strict=True)

    batch = rand_batch(device=device)
    for width in (64, 48, 32, 16):
        ref.dod_state.fixed_width = width
        hub.dod_state.fixed_width = width
        with torch.no_grad():
            a = ref(**batch).logits
            b = hub(**batch).logits
        diff = (a - b).abs().max().item()
        check(f"hub layout == head-major at width {width}", diff < 1e-5, f"max|Δ|={diff:.2e}")


def test_hub_grad_sparsity(device):
    width = 48
    model = build_dod_model("roberta-base", 2, kernel_ratio=0.25, seed=0,
                            fixed_width=width, layout="hub").to(device).eval()
    batch = rand_batch(device=device)
    loss = F.cross_entropy(model(**batch).logits, torch.tensor([0, 1, 0], device=device))
    loss.backward()
    H = model.config.num_attention_heads
    hd = model.config.hidden_size // H
    point = width * H * 4
    for i, layer in enumerate(model.roberta.encoder.layer):
        g = layer.attention.self.query.weight.grad
        check(f"hub L{i} q unused grad == 0", g[width * H:].abs().max().item() == 0.0)
        g = layer.attention.output.dense.weight.grad
        check(f"hub L{i} attn_out unused grad == 0", g[:, width * H:].abs().max().item() == 0.0)
        g = layer.intermediate.dense.weight.grad
        check(f"hub L{i} ffn_in unused grad == 0", g[point:].abs().max().item() == 0.0)


def test_checkpoint_roundtrip(device):
    import tempfile

    model = build_dod_model("roberta-base", 2, kernel_ratio=0.25, seed=0, layout="hub").to(device).eval()
    batch = rand_batch(device=device)
    with tempfile.TemporaryDirectory() as tmp:
        save_checkpoint(model, tmp, "roberta-base", "dod", kernel_ratio=0.25)
        with torch.no_grad():
            ref = model(**batch).logits
        reloaded, _ = load_dod_checkpoint(tmp, 2, layout="hub")
        reloaded.to(device).eval()
        with torch.no_grad():
            out = reloaded(**batch).logits
        diff = (ref - out).abs().max().item()
        check("hub checkpoint round-trip", diff < 1e-5, f"max|Δ|={diff:.2e}")

        # The checkpoint stores the HF layout, so a plain HF model can load it.
        import torch as _torch
        plain = build_plain_model("roberta-base", 2)
        plain.load_state_dict(_torch.load(os.path.join(tmp, "pytorch_model.bin"), map_location="cpu"),
                              strict=True)
        plain.to(device).eval()
        with torch.no_grad():
            plain_out = plain(**batch).logits
        diff2 = (ref - plain_out).abs().max().item()
        check("checkpoint loads into plain HF RoBERTa (full width)", diff2 < 1e-5, f"max|Δ|={diff2:.2e}")


def test_dynamic_padding(device):
    tokenizer_pad = 1
    seqs = [[101, 200, 201, 2], [101, 300, 2], [101, 400, 401, 402, 403, 2]]
    feats = [{"input_ids": s, "attention_mask": [1] * len(s), "label": 0} for s in seqs]
    fixed = PadCollator(tokenizer_pad, 16)(feats)
    dyn = PadCollator(tokenizer_pad, None)(feats)

    model = build_dod_model("roberta-base", 2, kernel_ratio=0.25, seed=0,
                            fixed_width=48).to(device).eval()
    with torch.no_grad():
        out_fixed = model(input_ids=fixed["input_ids"].to(device),
                          attention_mask=fixed["attention_mask"].to(device)).logits
        out_dyn = model(input_ids=dyn["input_ids"].to(device),
                        attention_mask=dyn["attention_mask"].to(device)).logits
    diff = (out_fixed - out_dyn).abs().max().item()
    check("dynamic padding == fixed padding (eval)", diff < 1e-5, f"max|Δ|={diff:.2e}")


def test_width_sampling(device):
    state = DODWidthState(0.25, 64, 12, seed=7)
    widths = set()
    state2 = DODWidthState(0.25, 64, 12, seed=7)
    for _ in range(200):
        widths.add(state.sample())
        widths.add(state2.sample())
    check("sampled widths within [core, hd]", min(widths) >= 16 and max(widths) <= 64,
          f"range={min(widths)}..{max(widths)}")
    check("sampling covers the range", len(widths) > 40, f"n={len(widths)}")
    a = DODWidthState(0.25, 64, 12, seed=7)
    b = DODWidthState(0.25, 64, 12, seed=7)
    seq_a = [a.sample() for _ in range(20)]
    seq_b = [b.sample() for _ in range(20)]
    check("sampling reproducible for a fixed seed", seq_a == seq_b)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    device = torch.device(args.device)
    print(f"device={device}")

    test_full_width_matches_hf(device)
    test_fixed_width_reference(device)
    test_grad_sparsity(device)
    test_adamw_decay(device)
    test_sdpa_vs_eager(device)
    test_hub_layout(device)
    test_hub_grad_sparsity(device)
    test_checkpoint_roundtrip(device)
    test_dynamic_padding(device)
    test_width_sampling(device)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
