"""Nested prefix initialization for DOD-RoBERTa.

Every module is initialized in two stages.

1. **rank** -- re-express the intermediate representation so that its first
   dimensions carry as much of the original signal as possible, i.e. every
   truncated prefix keeps the most informative part.
     * MLP: hidden units are sorted by their post-GELU activation variance.
       Only a permutation is allowed here: GELU is elementwise, so a rotation
       of the hidden layer would not commute with it.
     * attention QK and VO pairs: the intermediate outputs (q, k for QK; the
       context ``z = A V`` for VO) are re-expressed in their principal-component
       basis.  This is an *exact* change of basis for the pair
       (``q'k'^T = q k^T`` with ``q' = qP, k' = kP``; ``z'O' = zO`` with
       ``z' = zP_v, O' = P_v^T O``), so the full-width function is untouched.

2. **refit** -- the second layer of each pair is solved once in closed form so
   that every prefix width best reproduces the *full-width* output of the
   original model: MLP ``output.dense``, attention K (Q frozen) and the
   attention output projection O (V frozen).  The first layer keeps its ranked
   anchor.

Prefix weights ``alpha_m`` (m = k..n) put ``full_weight`` on the full width and
spread the remainder uniformly; ``keep`` / ``P`` are their prefix-count forms.
Targets come from the pretrained model itself on unlabeled calibration inputs.
"""

import copy
import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

from .model import build_plain_model, WEIGHTS, DOD_META


@dataclass
class NestedInitConfig:
    attn_min: int = 8            # smallest per-head prefix (1/8 of head_dim)
    mlp_min: int = 384           # smallest FFN hidden prefix (1/8 of intermediate_size)
    full_weight: float = 0.4     # weight mass on the full-width prefix
    ridge_rel: float = 1e-4
    cg_iters: int = 40           # inner CG for the K solve
    cg_tol: float = 1e-5
    score: str = "var"           # var | mean_abs  (MLP ranking)
    center: bool = False         # subtract the per-head mean before the PCA
    calib_size: int = 256
    heldout_size: int = 64
    batch_size: int = 32
    max_len: int = 128
    seed: int = 42
    device: str = "cuda"
    dtype: str = "float32"       # solver dtype (float64 for the exact tests)
    do_attn: bool = True         # ablation switches
    do_mlp: bool = True
    rank_only: bool = False      # stage 1 only (paired permutations, no re-basis / refit)


# --------------------------------------------------------------------------- #
# prefix weights: every width m in [k, n] is a target; alpha_m sums to one.
# --------------------------------------------------------------------------- #
def prefix_alpha(n: int, k: int, full_weight: float = 0.0,
                 device=None, dtype=torch.float64) -> torch.Tensor:
    """alpha over widths m = k..n; the full width m=n gets ``full_weight``."""
    widths = n - k + 1
    if widths <= 0:
        raise ValueError(f"empty prefix range k={k} > n={n}")
    a = torch.full((widths,), (1.0 - full_weight) / max(widths - 1, 1),
                   device=device, dtype=dtype)
    a[-1] = full_weight if widths > 1 else 1.0
    return a


def prefix_keep(n: int, k: int, full_weight: float = 0.0,
                device=None, dtype=torch.float64) -> torch.Tensor:
    """keep[j] = sum_{m>j} alpha_m : probability that channel j survives."""
    a = prefix_alpha(n, k, full_weight, device, dtype)
    full = torch.zeros(n + 1, device=device, dtype=dtype)
    full[k:] = a
    return full.flip(0).cumsum(0).flip(0)[1:]


def prefix_matrix(keep: torch.Tensor) -> torch.Tensor:
    """P_ij = keep[max(i, j)] = min(keep_i, keep_j) (keep is non-increasing)."""
    return torch.minimum(keep[:, None], keep[None, :])


# --------------------------------------------------------------------------- #
# linear algebra helpers
# --------------------------------------------------------------------------- #
def _chol_factor(A: torch.Tensor) -> torch.Tensor:
    """Cholesky with an escalating relative jitter (feature Grams are often
    rank-deficient or badly scaled in the low-variance tail)."""
    orig = A.dtype
    A64 = A.double()
    eye = torch.eye(A64.shape[0], dtype=torch.float64, device=A64.device)
    scale = A64.diagonal().abs().mean().clamp_min(1e-30)
    for rel in (0.0, 1e-10, 1e-8, 1e-6, 1e-4, 1e-2):
        try:
            return torch.linalg.cholesky(A64 + (rel * scale) * eye).to(orig)
        except Exception:
            continue
    return torch.linalg.cholesky(A64 + scale * eye).to(orig)


def _chol_solve(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    return torch.cholesky_solve(B.to(A.dtype), _chol_factor(A))


def _pcg(op, precond, rhs: torch.Tensor, x0: torch.Tensor, iters: int, tol: float):
    """Preconditioned conjugate gradients for an SPD operator on matrices."""
    x = x0.clone()
    r = rhs - op(x)
    target = tol * rhs.norm().clamp_min(1e-30)
    if r.norm() <= target:
        return x, 0, float(r.norm())
    z = precond(r)
    p = z.clone()
    rz = (r * z).sum()
    used = 0
    for it in range(1, iters + 1):
        used = it
        ap = op(p)
        curv = (p * ap).sum()
        if curv <= 0:
            break
        step = rz / curv
        x = x + step * p
        r = r - step * ap
        if r.norm() <= target:
            break
        z = precond(r)
        rz_new = (r * z).sum()
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x, used, float(r.norm())


def _mean_diag(op, shape, device, dtype=torch.float32) -> float:
    """Estimate the mean diagonal of an SPD operator with a Rademacher probe."""
    z = (torch.randint(0, 2, shape, device=device, dtype=torch.int8) * 2 - 1).to(dtype)
    return float((z * op(z)).sum() / z.numel())


def _xbar(x: torch.Tensor) -> torch.Tensor:
    return torch.cat([x, torch.ones(*x.shape[:-1], 1, device=x.device, dtype=x.dtype)], dim=-1)


def prefix_basis(C: torch.Tensor) -> torch.Tensor:
    """Principal-component basis of a per-head second moment.

    ``C`` is (H, D, D); returns (H, D, D) with the basis in the columns, ordered
    by eigenvalue descending.  Signs are fixed deterministically.
    """
    _, V = torch.linalg.eigh(C.double())
    V = V.flip(-1)                                   # eigenvalues descending
    j = V.abs().argmax(dim=1, keepdim=True)
    sgn = torch.sign(torch.gather(V, 1, j))
    sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    return V * sgn


# --------------------------------------------------------------------------- #
# stage-2 solvers (unit tested against explicit least-squares oracles)
# --------------------------------------------------------------------------- #
def solve_mlp_dense(G: torch.Tensor, W0: torch.Tensor, keep: torch.Tensor,
                    lam: float) -> torch.Tensor:
    """Closed-form shared ``output.dense`` for every hidden prefix k..F.

    minimise  sum_m alpha_m ||H D_m W - H W0||^2 / n + lam ||W - W0||^2
    with G = H^T H / n (F,F), W0 (F,C), keep (F,).
    """
    eye = torch.eye(G.shape[0], dtype=G.dtype, device=G.device)
    A = prefix_matrix(keep) * G + lam * eye
    B = keep[:, None] * (G @ W0) + lam * W0
    return _chol_solve(A, B)


def qk_solve(side: str, batches: Sequence[Dict[str, torch.Tensor]], head: int,
             U_frozen: torch.Tensor, U0: torch.Tensor, U_init: torch.Tensor,
             P: torch.Tensor, keep: torch.Tensor, c2: float,
             lam: Optional[float] = None, ridge_rel: float = 1e-4,
             iters: int = 40, tol: float = 1e-5):
    """One ridge half-step of the QK pair: update K given Q (side='k') or the
    mirror (side='q').  ``batches`` hold ``xb`` (B,N,C+1) and ``q0``/``k0``
    (B,N,H,D) teacher targets."""
    stats, rhs = [], torch.zeros_like(U_init)
    for b in batches:
        xb = b["xb"]
        q0 = b["q0"][:, :, head, :]
        k0 = b["k0"][:, :, head, :]
        XtX = xb.transpose(1, 2) @ xb
        if side == "k":
            other = xb @ U_frozen                       # Q
            cross = q0.transpose(1, 2) @ other          # q0^T Q
            xt = xb.transpose(1, 2) @ k0                # Xbar^T k0
        else:
            other = xb @ U_frozen                       # K
            cross = k0.transpose(1, 2) @ other          # k0^T K
            xt = xb.transpose(1, 2) @ q0
        Bmat = (other.transpose(1, 2) @ other) * P
        rhs += (xt @ (cross * keep)).sum(0)
        stats.append((XtX, Bmat))
    rhs = rhs * c2

    def op_data(V):
        out = 0
        for XtX, Bmat in stats:
            out = out + (XtX @ (V.unsqueeze(0) @ Bmat)).sum(0)
        return out * c2

    if lam is None:
        lam = ridge_rel * _mean_diag(op_data, tuple(U_init.shape),
                                     U_init.device, U_init.dtype)
    Mt = sum(XtX.sum(0) for XtX, _ in stats)
    Bt = sum(Bmat.sum(0) for _, Bmat in stats)
    Lm, Lb = _chol_factor(Mt), _chol_factor(Bt)

    def precond(R):
        Y = torch.cholesky_solve(R, Lm)
        return torch.cholesky_solve(Y.transpose(0, 1).contiguous(), Lb).transpose(0, 1)

    def obj(V):
        return (0.5 * (V * op_data(V)).sum() - (V * rhs).sum()
                + 0.5 * lam * ((V - U0) ** 2).sum())

    new, used, rnorm = _pcg(lambda V: op_data(V) + lam * V, precond,
                            rhs + lam * U0, U_init, iters, tol)
    accepted = float(obj(new)) <= float(obj(U_init)) + 1e-9 * abs(float(obj(U_init))) + 1e-30
    return (new if accepted else U_init.clone()), {
        "accepted": bool(accepted), "cg_iters": used, "cg_residual": rnorm,
        "lam": float(lam)}


def solve_output_from_v(G: torch.Tensor, XTY: torch.Tensor, U: torch.Tensor,
                        W0: torch.Tensor, P: torch.Tensor, keep: torch.Tensor,
                        ridge_rel: float = 1e-4) -> torch.Tensor:
    """Closed-form O given V for the decoupled per-token VO pair.

    minimise  sum_m alpha_m ||Xbar U D_m W - Xbar U0 W0||^2 / n + lam ||W - W0||^2
    with U frozen, so the problem is linear in W.  ``G`` = Xbar^T Xbar / n
    (C+1,C+1), ``XTY`` = Xbar^T (teacher per-head contribution) / n (C+1,C).
    """
    aw = (U.t() @ G @ U) * P
    lam = ridge_rel * max(float(aw.diagonal().mean()), 1e-30)
    eye = torch.eye(W0.shape[0], dtype=G.dtype, device=G.device)
    return torch.linalg.solve(aw + lam * eye, keep[:, None] * (U.t() @ XTY) + lam * W0)


# --------------------------------------------------------------------------- #
class RobertaNestedInit:
    def __init__(self, model_name: str = "roberta-base", num_labels: int = 2,
                 cfg: Optional[NestedInitConfig] = None, model=None):
        self.cfg = cfg or NestedInitConfig()
        if model is None:
            torch.manual_seed(self.cfg.seed)
            model = build_plain_model(model_name, num_labels)
        self.model = model.to(self.cfg.device).eval()
        self.model.requires_grad_(False)   # weights are written directly
        self.teacher = copy.deepcopy(self.model)
        self.teacher.requires_grad_(False)
        self.teacher.eval()
        self.layers = self.model.roberta.encoder.layer
        self.H = self.model.config.num_attention_heads
        self.D = self.model.config.hidden_size // self.H
        self.C = self.model.config.hidden_size
        self.F = self.model.config.intermediate_size
        self.scale = self.D ** -0.5
        self.calib: List[Dict[str, torch.Tensor]] = []
        self.heldout: List[Dict[str, torch.Tensor]] = []
        self.log: Dict = {"config": dict(vars(self.cfg))}

    # --------------------------------------------------------------- inputs
    def set_calibration(self, batches):
        self.calib = [{"input_ids": b["input_ids"].to(self.cfg.device),
                       "attention_mask": b["attention_mask"].to(self.cfg.device)}
                      for b in batches]

    def set_heldout(self, batches):
        self.heldout = [{"input_ids": b["input_ids"].to(self.cfg.device),
                         "attention_mask": b["attention_mask"].to(self.cfg.device)}
                        for b in batches]

    def _dt(self):
        return torch.float64 if self.cfg.dtype == "float64" else torch.float32

    def _ext_mask(self, mask):
        return (1.0 - mask[:, None, None, :].to(torch.float32)) * torch.finfo(torch.float32).min

    @torch.no_grad()
    def _capture(self, mod, batches):
        outs = []
        for b in batches:
            holder = {}
            h = mod.register_forward_pre_hook(lambda m, inp, _h=holder: _h.__setitem__("x", inp[0]))
            self.model.roberta(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
            h.remove()
            outs.append(holder["x"].detach())
        return outs

    def _prefix_setup(self, n, k):
        k = min(max(int(k), 1), n)
        dev, dt = self.cfg.device, self._dt()
        alpha = prefix_alpha(n, k, self.cfg.full_weight, device=dev, dtype=dt)
        keep = prefix_keep(n, k, self.cfg.full_weight, device=dev, dtype=dt)
        return k, alpha, keep, prefix_matrix(keep)

    def _head_view(self, x, B=None):
        B = B or x.shape[0]
        return x.reshape(B, x.shape[1], self.H, self.D)

    # ---------------------------------------------------------- stage 1: MLP
    @torch.no_grad()
    def mlp_order(self):
        """Order hidden units by their post-GELU activation variance."""
        dev = self.cfg.device
        L = len(self.layers)
        acc = [{"s1": torch.zeros(self.F, dtype=torch.float64, device=dev),
                "s2": torch.zeros(self.F, dtype=torch.float64, device=dev),
                "n": 0.0} for _ in range(L)]
        hooks = []
        for i, layer in enumerate(self.layers):
            def h_mlp(mod, inp, out, i=i):
                h = out * m3
                acc[i]["s1"] += h.sum((0, 1)).double()
                acc[i]["s2"] += (h * h).sum((0, 1)).double()
            hooks.append(layer.intermediate.register_forward_hook(h_mlp))
        for b in self.calib:
            m3 = b["attention_mask"].float().unsqueeze(-1)
            self.model.roberta(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
            for i in range(L):
                acc[i]["n"] += float(b["attention_mask"].sum())
        for h in hooks:
            h.remove()
        perms = []
        for i in range(L):
            a, n = acc[i], max(acc[i]["n"], 1.0)
            mean = a["s1"] / n
            score = mean.abs() if self.cfg.score == "mean_abs" else (
                (a["s2"] / n - mean * mean).clamp_min(0))
            perms.append(torch.argsort(score, descending=True, stable=True))
        self.log["mlp_order"] = {"score": self.cfg.score,
                                 "tokens": float(sum(a["n"] for a in acc))}
        return perms

    @torch.no_grad()
    def apply_mlp_permutations(self, perms):
        for i, layer in enumerate(self.layers):
            p = perms[i]
            up, down = layer.intermediate.dense, layer.output.dense
            up.weight.copy_(up.weight[p])
            up.bias.copy_(up.bias[p])
            down.weight.copy_(down.weight[:, p])

    # ------------------------------------------------ stage 1: attention rank
    @torch.no_grad()
    def attn_order(self):
        """Per-head channel order by var(q)+var(k) (paired) and var(context)."""
        dev = self.cfg.device
        L, H, D = len(self.layers), self.H, self.D
        acc = [{"q1": torch.zeros(H, D, dtype=torch.float64, device=dev),
                "q2": torch.zeros(H, D, dtype=torch.float64, device=dev),
                "k1": torch.zeros(H, D, dtype=torch.float64, device=dev),
                "k2": torch.zeros(H, D, dtype=torch.float64, device=dev),
                "z1": torch.zeros(H, D, dtype=torch.float64, device=dev),
                "z2": torch.zeros(H, D, dtype=torch.float64, device=dev),
                "n": 0.0} for _ in range(L)]
        hooks = []
        for i, layer in enumerate(self.layers):
            def h_q(mod, inp, out, i=i):
                v = out.view(out.shape[0], out.shape[1], H, D) * m4
                acc[i]["q1"] += v.sum((0, 1)).double(); acc[i]["q2"] += (v * v).sum((0, 1)).double()
            def h_k(mod, inp, out, i=i):
                v = out.view(out.shape[0], out.shape[1], H, D) * m4
                acc[i]["k1"] += v.sum((0, 1)).double(); acc[i]["k2"] += (v * v).sum((0, 1)).double()
            def h_z(mod, inp, out, i=i):
                c = out[0]
                v = c.view(c.shape[0], c.shape[1], H, D) * m4
                acc[i]["z1"] += v.sum((0, 1)).double(); acc[i]["z2"] += (v * v).sum((0, 1)).double()
            hooks += [layer.attention.self.query.register_forward_hook(h_q),
                      layer.attention.self.key.register_forward_hook(h_k),
                      layer.attention.self.register_forward_hook(h_z)]
        for b in self.calib:
            m4 = b["attention_mask"].float().unsqueeze(-1).unsqueeze(-1)
            self.model.roberta(input_ids=b["input_ids"], attention_mask=b["attention_mask"])
            for i in range(L):
                acc[i]["n"] += float(b["attention_mask"].sum())
        for h in hooks:
            h.remove()

        def score(s1, s2, n):
            mean = s1 / n
            return mean.abs() if self.cfg.score == "mean_abs" else (s2 / n - mean * mean).clamp_min(0)

        perms = []
        for i in range(L):
            a = acc[i]
            n = max(a["n"], 1.0)
            qk = score(a["q1"], a["q2"], n) + score(a["k1"], a["k2"], n)
            perms.append({"qk": torch.argsort(qk, dim=-1, descending=True, stable=True),
                          "vo": torch.argsort(score(a["z1"], a["z2"], n), dim=-1,
                                              descending=True, stable=True)})
        self.log["attn_order"] = {"score": self.cfg.score}
        return perms

    @torch.no_grad()
    def apply_attn_permutations(self, perms):
        H, D = self.H, self.D
        for i, layer in enumerate(self.layers):
            p_qk, p_vo = perms[i]["qk"], perms[i]["vo"]
            ar = torch.arange(H, device=p_qk.device)
            for name in ("query", "key"):
                lin = getattr(layer.attention.self, name)
                lin.weight.copy_(lin.weight.view(H, D, -1)[ar[:, None], p_qk].reshape_as(lin.weight))
                lin.bias.copy_(lin.bias.view(H, D)[ar[:, None], p_qk].reshape_as(lin.bias))
            lin = layer.attention.self.value
            lin.weight.copy_(lin.weight.view(H, D, -1)[ar[:, None], p_vo].reshape_as(lin.weight))
            lin.bias.copy_(lin.bias.view(H, D)[ar[:, None], p_vo].reshape_as(lin.bias))
            out = layer.attention.output.dense
            w = out.weight.view(-1, H, D)
            out.weight.copy_(w[:, ar[:, None], p_vo].reshape_as(out.weight))

    # ------------------------------------------------------- attention pair
    @torch.no_grad()
    def _attn_ctx(self, i, x, mask, teacher=False):
        net = self.teacher if teacher else self.model
        att = net.roberta.encoder.layer[i].attention.self
        B, N, _ = x.shape
        m3 = mask.float().unsqueeze(-1)
        q = (att.query(x) * m3).view(B, N, self.H, self.D).transpose(1, 2)
        k = (att.key(x) * m3).view(B, N, self.H, self.D).transpose(1, 2)
        v = (att.value(x) * m3).view(B, N, self.H, self.D).transpose(1, 2)
        scores = q @ k.transpose(-1, -2) * self.scale + self._ext_mask(mask)
        return (F.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape(B, N, self.H * self.D)

    @torch.no_grad()
    def _teacher_qk(self, i, x):
        t = self.teacher.roberta.encoder.layer[i].attention.self
        B, N, _ = x.shape
        return (t.query(x).view(B, N, self.H, self.D),
                t.key(x).view(B, N, self.H, self.D))

    @torch.no_grad()
    def _teacher_value(self, i, x):
        t = self.teacher.roberta.encoder.layer[i].attention.self
        return t.value(x).view(*x.shape[:2], self.H, self.D)

    @torch.no_grad()
    def attention_init(self, i, x_list):
        """rank (PCA re-basis of the QK and VO pairs) then refit (K given Q,
        O given V).  The re-basis is exact; only the refit moves the weights."""
        cfg, H, D, C, dev = self.cfg, self.H, self.D, self.C, self.cfg.device
        dt = self._dt()
        layer = self.layers[i]
        _, _, keep, P = self._prefix_setup(D, cfg.attn_min)
        keep, P, c2 = keep.to(dt), P.to(dt), self.scale ** 2
        qlin, klin = layer.attention.self.query, layer.attention.self.key
        vlin, olin = layer.attention.self.value, layer.attention.output.dense
        tlayer = self.teacher.roberta.encoder.layer[i]

        # stage 1: uncentred second moments of the pair outputs, per head
        Cqk = torch.zeros(H, D, D, dtype=torch.float64, device=dev)
        Cvo = torch.zeros(H, D, D, dtype=torch.float64, device=dev)
        for x, b in zip(x_list, self.calib):
            m3 = b["attention_mask"].float().unsqueeze(-1)
            q = (qlin(x) * m3).reshape(-1, H, D).double()
            k = (klin(x) * m3).reshape(-1, H, D).double()
            z = self._attn_ctx(i, x, b["attention_mask"]).reshape(-1, H, D).double()
            if cfg.center:
                q = q - q.mean(0, keepdim=True)
                k = k - k.mean(0, keepdim=True)
                z = z - z.mean(0, keepdim=True)
            Cqk += torch.einsum("nhd,nhe->hde", q, q) + torch.einsum("nhd,nhe->hde", k, k)
            Cvo += torch.einsum("nhd,nhe->hde", z, z)
        Pqk = prefix_basis(Cqk).to(dt)
        Pvo = prefix_basis(Cvo).to(dt)

        def rotate(lin, Pb):
            w = lin.weight.detach().to(dt).view(H, D, -1)
            bvec = lin.bias.detach().to(dt).view(H, D)
            lin.weight.copy_(torch.bmm(Pb.transpose(1, 2), w).reshape_as(lin.weight))
            lin.bias.copy_(torch.einsum("hde,he->hd", Pb, bvec).reshape_as(lin.bias))

        rotate(qlin, Pqk)
        rotate(klin, Pqk)
        rotate(vlin, Pvo)
        w = olin.weight.detach().to(dt).view(C, H, D)
        olin.weight.copy_(torch.einsum("hed,che->chd", Pvo, w).reshape_as(olin.weight))

        # stage 2a: K given the ranked Q
        def u_of(lin):
            w = lin.weight.detach().to(dt).view(H, D, C).permute(0, 2, 1)
            bvec = lin.bias.detach().to(dt).view(H, D).unsqueeze(1)
            return torch.cat([w, bvec], dim=1).contiguous()

        UQ0, UK0 = u_of(qlin), u_of(klin)
        data = []
        for x, b in zip(x_list, self.calib):
            m3 = b["attention_mask"].float().unsqueeze(-1)
            q0, k0 = self._teacher_qk(i, x)
            data.append({"xb": _xbar(x * m3).to(dt),
                         "q0": (q0 * m3.unsqueeze(-1)).to(dt).contiguous(),
                         "k0": (k0 * m3.unsqueeze(-1)).to(dt).contiguous()})
        UK = UK0.clone()
        info = []
        for h in range(H):
            UK[h], st = qk_solve("k", data, h, UQ0[h], UK0[h], UK0[h], P, keep, c2,
                                 ridge_rel=cfg.ridge_rel, iters=cfg.cg_iters, tol=cfg.cg_tol)
            info.append(st)
        klin.weight.copy_(UK[:, :C, :].permute(0, 2, 1).reshape_as(klin.weight))
        klin.bias.copy_(UK[:, C, :].reshape_as(klin.bias))

        # stage 2b: O given the ranked V (per-token target, no attention maps)
        U0 = torch.cat([vlin.weight.detach().to(dt).view(H, D, C).permute(0, 2, 1),
                        vlin.bias.detach().to(dt).view(H, D).unsqueeze(1)],
                       dim=1).contiguous()
        W0 = olin.weight.detach().to(dt).view(C, H, D).permute(1, 2, 0).contiguous()
        W0t = tlayer.attention.output.dense.weight.detach().to(dt) \
            .view(C, H, D).permute(1, 2, 0).contiguous()
        G = torch.zeros(C + 1, C + 1, dtype=dt, device=dev)
        XTY = torch.zeros(H, C + 1, C, dtype=dt, device=dev)
        n_tok = 0.0
        for x, b in zip(x_list, self.calib):
            m3 = b["attention_mask"].float().unsqueeze(-1)
            xb = _xbar(x * m3).to(dt)
            G += torch.einsum("bnp,bnq->pq", xb, xb)
            y0 = torch.einsum("bnhd,hdc->bhnc", self._teacher_value(i, x).to(dt), W0t)
            XTY += torch.einsum("bnp,bhnc->hpc", xb, y0)
            n_tok += float(b["attention_mask"].sum())
        G /= max(n_tok, 1.0)
        XTY /= max(n_tok, 1.0)
        W = W0.clone()
        for h in range(H):
            W[h] = solve_output_from_v(G, XTY[h], U0[h], W0[h], P, keep, cfg.ridge_rel)
        olin.weight.copy_(W.permute(2, 0, 1).reshape_as(olin.weight))
        self.log.setdefault("attention", []).append(
            {"layer": i, "tokens": n_tok, "k_accepted": all(x["accepted"] for x in info),
             "k_cg_iters": [x["cg_iters"] for x in info]})

    # --------------------------------------------------------- stage 2: MLP
    @torch.no_grad()
    def mlp_solve(self, i, x_list):
        cfg, dev = self.cfg, self.cfg.device
        layer = self.layers[i]
        _, _, keep, _ = self._prefix_setup(self.F, cfg.mlp_min)
        up, down = layer.intermediate.dense, layer.output.dense
        W0 = down.weight.detach().to(self._dt()).t().contiguous()      # (F,C)
        G = torch.zeros(self.F, self.F, dtype=torch.float64, device=dev)
        n_tok = 0.0
        for x, b in zip(x_list, self.calib):
            m3 = b["attention_mask"].float().unsqueeze(-1)
            h = layer.intermediate.intermediate_act_fn(up(x * m3)) * m3
            h = h.reshape(-1, self.F).double()
            G += h.t() @ h
            n_tok += float(b["attention_mask"].sum())
        G /= max(n_tok, 1.0)
        lam = cfg.ridge_rel * max(float(G.diagonal().mean()), 1e-30)
        down.weight.copy_(solve_mlp_dense(G, W0.double(), keep.double(), lam).t())
        self.log.setdefault("mlp", []).append({"layer": i, "tokens": n_tok, "lambda": lam})

    # -------------------------------------------------------------- pipeline
    def reconstruct(self):
        """Rank then refit (or, with ``rank_only``, rank only)."""
        t0 = time.time()
        if self.cfg.do_mlp:
            self.apply_mlp_permutations(self.mlp_order())
        if self.cfg.rank_only:
            if self.cfg.do_attn:
                self.apply_attn_permutations(self.attn_order())
            self.log["reconstruct_seconds"] = round(time.time() - t0, 1)
            self.log["rank_only"] = True
            return self.model
        for i in range(len(self.layers)):
            t_layer = time.time()
            xa = self._capture(self.layers[i].attention.self.query, self.calib)
            if self.cfg.do_attn:
                self.attention_init(i, xa)
            if self.cfg.do_mlp:
                xm = self._capture(self.layers[i].intermediate.dense, self.calib)
                self.mlp_solve(i, xm)
            self.log.setdefault("timing", []).append(
                {"layer": i, "seconds": round(time.time() - t_layer, 2)})
            print(f"  layer {i:02d} initialized in {time.time() - t_layer:.1f}s", flush=True)
        self.log["reconstruct_seconds"] = round(time.time() - t0, 1)
        return self.model

    # --------------------------------------------------------------- checks
    @torch.no_grad()
    def encoder_outputs(self, model, batches):
        return [model.roberta(input_ids=b["input_ids"],
                              attention_mask=b["attention_mask"]).last_hidden_state
                .detach().float().cpu() for b in batches]

    @torch.no_grad()
    def drift(self, batches=None):
        batches = batches or self.heldout
        if not batches:
            return {}
        stu = self.encoder_outputs(self.model, batches)
        tea = self.encoder_outputs(self.teacher, batches)
        mse = [float(((a - b) ** 2).mean()) for a, b in zip(stu, tea)]
        var = [float((b ** 2).mean()) for b in tea]
        cos = [float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0)) for a, b in zip(stu, tea)]
        return {"heldout_hidden_mse": sum(mse) / len(mse),
                "heldout_hidden_nmse": sum(m / max(v, 1e-12) for m, v in zip(mse, var)) / len(mse),
                "heldout_hidden_cosine": sum(cos) / len(cos)}

    @torch.no_grad()
    def local_drift(self, batches=None):
        """Per-layer full-width attention-output drift on the held-out inputs."""
        batches = batches or self.heldout
        rows = []
        for i in range(len(self.layers)):
            xs = self._capture(self.layers[i].attention.self.query, batches)
            num = den = 0.0
            for x, b in zip(xs, batches):
                m3 = b["attention_mask"].float().unsqueeze(-1)
                stu = self.layers[i].attention.output.dense(
                    self._attn_ctx(i, x, b["attention_mask"])) * m3
                tea = self.teacher.roberta.encoder.layer[i].attention.output.dense(
                    self._attn_ctx(i, x, b["attention_mask"], teacher=True)) * m3
                num += float(((stu - tea) ** 2).sum())
                den += float((tea ** 2).sum())
            rows.append({"layer": i, "attn_out_nmse": num / max(den, 1e-30)})
        return rows

    # ----------------------------------------------------------------- save
    def save(self, out_dir, extra: Optional[Dict] = None):
        os.makedirs(out_dir, exist_ok=True)
        torch.save(self.model.state_dict(), os.path.join(out_dir, WEIGHTS))
        self.model.config.save_pretrained(out_dir)
        info = {"method": "nested-init", "model_name": "roberta-base"}
        info.update(extra or {})
        with open(os.path.join(out_dir, DOD_META), "w") as f:
            json.dump(info, f, indent=2)
        self.log.update(self.drift())
        self.log["local_drift"] = self.local_drift()
        with open(os.path.join(out_dir, "nested_init_log.json"), "w") as f:
            json.dump(self.log, f, indent=2)
        return out_dir
