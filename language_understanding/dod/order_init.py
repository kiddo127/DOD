"""Order init: order-only (variance-sorted) initialization for RoBERTa.

Before DOD training the pretrained encoder is re-ordered so that the most
informative dimensions come first, which makes every dimension prefix a better
subnetwork while leaving the full-width function unchanged:

  * MLP hidden units sorted by post-GELU activation variance;
  * attention QK channels per head sorted by var(q) + var(k);
  * attention V/O channels per head sorted by var(context = A V).

The resulting ``state_dict`` has the plain HF layout, so a full-width model is
functionally identical to the pretrained model (measured drift ~1e-7).
"""

import copy
import json
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from .model import DOD_META, WEIGHTS, build_plain_model


@dataclass
class OrderInitConfig:
    score: str = "var"           # var | mean_abs
    calib_size: int = 256
    heldout_size: int = 32
    batch_size: int = 32
    max_len: int = 128
    seed: int = 42
    device: str = "cuda"
    dtype: str = "float32"
    do_attn: bool = True
    do_mlp: bool = True


class RobertaOrderInit:
    """Order-only variance sort for a RoBERTa-base encoder."""

    def __init__(self, model_name: str = "roberta-base", num_labels: int = 2,
                 cfg: Optional[OrderInitConfig] = None, model=None):
        self.cfg = cfg or OrderInitConfig()
        if model is None:
            torch.manual_seed(self.cfg.seed)
            model = build_plain_model(model_name, num_labels)
        self.model = model.to(self.cfg.device).eval()
        self.model.requires_grad_(False)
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

    # ------------------------------------------------------------------ MLP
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

    # ------------------------------------------------------------ attention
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

    # -------------------------------------------------------------- pipeline
    def reconstruct(self):
        """Apply the order-only permutations (MLP, then attention)."""
        t0 = time.time()
        if self.cfg.do_mlp:
            self.apply_mlp_permutations(self.mlp_order())
        if self.cfg.do_attn:
            self.apply_attn_permutations(self.attn_order())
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
        info = {"method": "order-init", "model_name": "roberta-base"}
        info.update(extra or {})
        with open(os.path.join(out_dir, DOD_META), "w") as f:
            json.dump(info, f, indent=2)
        self.log.update(self.drift())
        self.log["local_drift"] = self.local_drift()
        with open(os.path.join(out_dir, "order_init_log.json"), "w") as f:
            json.dump(self.log, f, indent=2)
        return out_dir
