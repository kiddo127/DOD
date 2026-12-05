"""Numerical acceptance tests for dod/nested_init.py.

Every stage-2 solver is checked against an explicitly built least-squares
oracle, and the stage-1 attention re-basis is checked against the exact
pair identities q'k'^T = qk^T and z'O' = zO.

Run: python tests/test_nested_init.py
"""

import copy
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from transformers import RobertaConfig, RobertaForSequenceClassification

from dod.nested_init import (
    NestedInitConfig,
    RobertaNestedInit,
    prefix_alpha,
    prefix_basis,
    prefix_keep,
    prefix_matrix,
    qk_solve,
    solve_mlp_dense,
    solve_output_from_v,
)

torch.manual_seed(0)
F64 = torch.float64


def check(name, ok, detail=""):
    print(("PASS" if ok else "FAIL"), name, detail)
    if not ok:
        raise AssertionError(name)


# --------------------------------------------------------------------------- #
def test_prefix_weights():
    for n, k, beta in [(6, 1, 0.0), (8, 3, 0.3), (4, 4, 0.5), (5, 2, 0.7)]:
        alpha = prefix_alpha(n, k, beta)
        keep = torch.zeros(n, dtype=F64)
        for idx, m in enumerate(range(k, n + 1)):
            keep[:m] += alpha[idx]
        keep2 = prefix_keep(n, k, beta)
        check("prefix_keep brute force", torch.allclose(keep, keep2, atol=1e-15))
        Pb = torch.zeros(n, n, dtype=F64)
        for i in range(n):
            for j in range(n):
                Pb[i, j] = sum(float(alpha[idx]) for idx, m in enumerate(range(k, n + 1))
                               if m > max(i, j))
        check("prefix_matrix brute force", torch.allclose(prefix_matrix(keep2), Pb, atol=1e-15))
        check("alpha normalised", abs(float(alpha.sum()) - 1.0) < 1e-12)
        check("full weight honoured",
              abs(float(alpha[-1]) - (beta if n > k else 1.0)) < 1e-12)


def test_mlp_oracle():
    Fd, C, ntok, k = 7, 3, 23, 3
    g = torch.Generator().manual_seed(0)
    Hm = torch.randn(ntok, Fd, dtype=F64, generator=g)
    W0 = torch.randn(Fd, C, dtype=F64, generator=g)
    alpha = prefix_alpha(Fd, k, 0.25)
    keep = prefix_keep(Fd, k, 0.25)
    lam = 0.05
    G = Hm.t() @ Hm / ntok
    W = solve_mlp_dense(G, W0, keep, lam)

    # every prefix must reproduce the *full-width* teacher output H W0
    blocks, targets = [], []
    for idx, m in enumerate(range(k, Fd + 1)):
        Dm = torch.diag((torch.arange(Fd) < m).to(F64))
        w = float(alpha[idx]) ** 0.5 / ntok ** 0.5   # objective is normalised by n
        blocks.append(w * (Hm @ Dm))
        targets.append(w * (Hm @ W0))
    A = torch.cat(blocks + [lam ** 0.5 * torch.eye(Fd, dtype=F64)], 0)
    t = torch.cat(targets + [lam ** 0.5 * W0], 0)
    Wo = torch.linalg.lstsq(A, t).solution
    check("MLP closed form == stacked ridge oracle",
          torch.allclose(W, Wo, atol=1e-11), f"maxdiff={(W - Wo).abs().max():.1e}")


def make_qk_batches(n_batches=2, B=2, N=5, Cs1=5, D=3, H=2):
    g = torch.Generator().manual_seed(1)
    out = []
    for _ in range(n_batches):
        xb = torch.randn(B, N, Cs1, dtype=F64, generator=g)
        xb[..., -1] = 1.0
        out.append({"xb": xb,
                    "q0": torch.randn(B, N, H, D, dtype=F64, generator=g),
                    "k0": torch.randn(B, N, H, D, dtype=F64, generator=g)})
    return out


def qk_oracle(side, batches, head, U_other, U0, widths, alpha, c, lam):
    Cs1, D = U0.shape
    rows, tgts = [], []
    for b in batches:
        xb, q0, k0 = b["xb"], b["q0"][:, :, head, :], b["k0"][:, :, head, :]
        for s in range(xb.shape[0]):
            X = xb[s]
            other = X @ U_other
            T = c * (q0[s] @ k0[s].t())
            for idx, m in enumerate(widths):
                keepdim = (torch.arange(D) < m).to(F64)
                if side == "q":
                    coef = (c * X[:, None, :, None] * other[None, :, None, :]
                            * keepdim[None, None, None, :])
                else:
                    coef = (c * other[:, None, None, :] * X[None, :, :, None]
                            * keepdim[None, None, None, :])
                w = float(alpha[idx]) ** 0.5
                rows.append(w * coef.reshape(-1, Cs1 * D))
                tgts.append(w * T.reshape(-1))
    A = torch.cat(rows + [lam ** 0.5 * torch.eye(Cs1 * D, dtype=F64)], 0)
    t = torch.cat(tgts + [lam ** 0.5 * U0.reshape(-1)], 0)
    return torch.linalg.lstsq(A, t).solution.reshape(Cs1, D)


def test_qk_oracle():
    batches = make_qk_batches()
    Cs1, D = batches[0]["xb"].shape[-1], 3
    widths = list(range(2, D + 1))
    alpha = prefix_alpha(D, 2, 0.3)
    keep = prefix_keep(D, 2, 0.3)
    Pw = prefix_matrix(keep)
    g = torch.Generator().manual_seed(2)
    U_other = torch.randn(Cs1, D, dtype=F64, generator=g)
    U0 = torch.randn(Cs1, D, dtype=F64, generator=g)
    U_init = U0 + 0.1 * torch.randn(Cs1, D, dtype=F64, generator=g)
    c, lam = 0.5, 0.02
    for side in ("q", "k"):
        U, info = qk_solve(side, batches, 0, U_other, U0, U_init, Pw, keep,
                           c ** 2, lam=lam, iters=400, tol=1e-14)
        Uo = qk_oracle(side, batches, 0, U_other, U0, widths, alpha, c, lam)
        check(f"QK[{side}] PCG == explicit oracle",
              torch.allclose(U, Uo, atol=1e-9),
              f"maxdiff={(U - Uo).abs().max():.1e} cg_iters={info['cg_iters']}")
        check(f"QK[{side}] accepted", info["accepted"])


def test_output_solve_oracle():
    """O given V: solve_output_from_v must match an explicit stacked ridge LS."""
    Cp1, D, C, n, k = 5, 3, 2, 40, 2
    g = torch.Generator().manual_seed(11)
    X = torch.randn(n, Cp1, dtype=F64, generator=g)
    X[:, -1] = 1.0
    U = torch.randn(Cp1, D, dtype=F64, generator=g)
    W0 = torch.randn(D, C, dtype=F64, generator=g)
    widths = list(range(k, D + 1))
    alpha = prefix_alpha(D, k, 0.3)
    keep = prefix_keep(D, k, 0.3)
    P = prefix_matrix(keep)
    G = X.t() @ X / n
    Y0 = X @ U @ W0
    XTY = X.t() @ Y0 / n
    lam = 0.05
    scale = float(((U.t() @ G @ U) * P).diagonal().mean())
    W = solve_output_from_v(G, XTY, U, W0, P, keep, ridge_rel=lam / scale)

    rows, tg = [], []
    for idx, m in enumerate(widths):
        Dm = torch.diag((torch.arange(D) < m).to(F64))
        Z = X @ U @ Dm
        w = float(alpha[idx]) ** 0.5 / n ** 0.5
        rows.append(w * Z)
        tg.append(w * Y0)
    A = torch.cat(rows + [lam ** 0.5 * torch.eye(D, dtype=F64)], 0)
    t = torch.cat(tg + [lam ** 0.5 * W0], 0)
    Wo = torch.linalg.lstsq(A, t).solution
    check("O|V closed form == stacked ridge oracle",
          torch.allclose(W, Wo, atol=1e-10), f"maxdiff={(W - Wo).abs().max():.1e}")


def test_pair_rebasis_exact():
    """Stage 1 must preserve q k^T (shared basis) and z O (V/O pair)."""
    H, D, C, n = 2, 6, 4, 32
    g = torch.Generator().manual_seed(5)
    q = torch.randn(n, H, D, dtype=F64, generator=g)
    k = torch.randn(n, H, D, dtype=F64, generator=g)
    z = torch.randn(n, H, D, dtype=F64, generator=g)
    O = torch.randn(H, D, C, dtype=F64, generator=g)

    Pqk = prefix_basis(torch.einsum("nhd,nhe->hde", q, q)
                       + torch.einsum("nhd,nhe->hde", k, k))
    q2 = torch.einsum("nhd,hde->nhe", q, Pqk)
    k2 = torch.einsum("nhd,hde->nhe", k, Pqk)
    check("QK re-basis preserves logits",
          torch.allclose((q2 * k2).sum(-1), (q * k).sum(-1), atol=1e-12))

    Pvo = prefix_basis(torch.einsum("nhd,nhe->hde", z, z))
    z2 = torch.einsum("nhd,hde->nhe", z, Pvo)
    O2 = torch.einsum("hde,hdc->hec", Pvo, O)      # O' = P^T O on the head dim
    y0 = torch.einsum("nhd,hdc->nhc", z, O)
    y2 = torch.einsum("nhd,hdc->nhc", z2, O2)
    check("VO re-basis preserves the output", torch.allclose(y2, y0, atol=1e-12))

    eye = torch.eye(D, dtype=F64).expand(H, D, D)
    check("basis orthonormal",
          torch.allclose(Pqk.transpose(1, 2) @ Pqk, eye, atol=1e-12)
          and torch.allclose(Pvo.transpose(1, 2) @ Pvo, eye, atol=1e-12))


def test_full_only_anchor():
    # With a single (full) prefix and targets generated by the anchor itself,
    # the solvers must stay exactly at the anchor.
    Cs1, D, ntok, C = 6, 4, 30, 3
    g = torch.Generator().manual_seed(6)
    U0 = torch.randn(Cs1, D, dtype=F64, generator=g)
    xb = torch.randn(1, ntok, Cs1, dtype=F64, generator=g)
    xb[..., -1] = 1.0
    q0 = (xb @ U0).unsqueeze(2)
    k0 = (xb @ U0).unsqueeze(2)
    batches = [{"xb": xb, "q0": q0, "k0": k0}]
    alpha = prefix_alpha(D, D, 1.0)
    keep = prefix_keep(D, D, 1.0)
    U, _ = qk_solve("k", batches, 0, U0, U0,
                    U0 + 0.2 * torch.randn(Cs1, D, dtype=F64, generator=g),
                    prefix_matrix(keep), keep, 0.25, lam=1e-8, iters=200, tol=1e-13)
    check("QK full-only stays at anchor", torch.allclose(U, U0, atol=1e-6),
          f"maxdiff={(U - U0).abs().max():.1e}")

    Hm = torch.randn(ntok, Cs1 - 1, dtype=F64, generator=g)
    W0 = torch.randn(Cs1 - 1, C, dtype=F64, generator=g)
    G = Hm.t() @ Hm / ntok
    W = solve_mlp_dense(G, W0, prefix_keep(Cs1 - 1, Cs1 - 1, 1.0), 1e-8)
    check("MLP full-only stays at anchor", torch.allclose(W, W0, atol=1e-8))


# --------------------------------------------------------------------------- #
def tiny_model():
    cfg = RobertaConfig(vocab_size=128, hidden_size=24, num_hidden_layers=2,
                        num_attention_heads=4, intermediate_size=48,
                        max_position_embeddings=64, type_vocab_size=1,
                        num_labels=2, hidden_act="gelu", pad_token_id=1)
    torch.manual_seed(0)
    model = RobertaForSequenceClassification(cfg)
    with torch.no_grad():           # make the outputs non-degenerate
        for p in model.parameters():
            if p.dim() > 1:
                p.mul_(3.0)
    return model.eval()


def tiny_batches(n=6, seq=12, vocab=128):
    g = torch.Generator().manual_seed(7)
    ids = torch.randint(5, vocab, (n, seq), generator=g)
    mask = torch.ones(n, seq, dtype=torch.long)
    mask[:, -3:] = 0
    ids[:, -3:] = 1
    return {"input_ids": ids, "attention_mask": mask}


def tiny_cfg(**kw):
    base = dict(attn_min=3, mlp_min=12, full_weight=0.4, calib_size=6,
                heldout_size=3, batch_size=6, max_len=12, device="cpu",
                dtype="float64", cg_iters=100, cg_tol=1e-9)
    base.update(kw)
    return NestedInitConfig(**base)


def test_pipeline_dense():
    model = tiny_model()
    calib = [tiny_batches(n=6), tiny_batches(n=4)]
    held = [tiny_batches(n=3)]
    init = RobertaNestedInit(cfg=tiny_cfg(), model=copy.deepcopy(model))
    init.set_calibration(calib)
    init.set_heldout(held)

    # stage 1 (MLP permutation) must be exact on its own
    perms = init.mlp_order()
    init.apply_mlp_permutations(perms)
    after = init.drift()
    check("MLP permutation preserves the encoder",
          after["heldout_hidden_mse"] < 1e-12,
          f"mse={after['heldout_hidden_mse']:.1e}")

    def prefix_nmse(width):
        xs = init._capture(init.layers[0].attention.self.query, calib)
        num = den = 0.0
        for x, b in zip(xs, calib):
            m3 = b["attention_mask"].float().unsqueeze(-1)
            layer = init.layers[0]
            q = (layer.attention.self.query(x) * m3).view(*x.shape[:2], init.H, init.D).transpose(1, 2)
            k = (layer.attention.self.key(x) * m3).view(*x.shape[:2], init.H, init.D).transpose(1, 2)
            v = (layer.attention.self.value(x) * m3).view(*x.shape[:2], init.H, init.D).transpose(1, 2)
            att = torch.softmax(q[..., :width] @ k[..., :width].transpose(-1, -2) * init.scale
                                + init._ext_mask(b["attention_mask"]), dim=-1)
            ctx = att @ v[..., :width]
            stu = sum(ctx[:, h] @ layer.attention.output.dense.weight[
                :, h * init.D:h * init.D + width].t() for h in range(init.H))
            stu = stu + layer.attention.output.dense.bias
            tea = layer.attention.output.dense(
                init._attn_ctx(0, x, b["attention_mask"], teacher=True))
            m = m3.expand_as(tea).bool()
            num += float(((stu - tea) ** 2)[m].sum())
            den += float((tea ** 2)[m].sum())
        return num / max(den, 1e-30)

    init.reconstruct()
    drift = init.drift()
    # the rank step is exact and the refit only moves the second layer, so the
    # full-width function must stay close (tiny random model: < 1% here)
    check("initialization keeps the full-width encoder close",
          drift["heldout_hidden_nmse"] < 0.05,
          f"full-width nmse={drift['heldout_hidden_nmse']:.4f}")
    p3 = prefix_nmse(3)
    check("prefix-3 attention error is finite", p3 == p3 and p3 < 1e3, f"nmse={p3:.3f}")

    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_nested_tmp")
    init.save(out_dir)
    check("checkpoint + log written",
          os.path.exists(os.path.join(out_dir, "nested_init_log.json")))
    import shutil
    shutil.rmtree(out_dir)


def main():
    test_prefix_weights()
    test_mlp_oracle()
    test_qk_oracle()
    test_output_solve_oracle()
    test_pair_rebasis_exact()
    test_full_only_anchor()
    test_pipeline_dense()
    print("\nall nested-init tests passed")


if __name__ == "__main__":
    main()
