"""Variance-sorted prefix initialization for DOD-Swin.

Order-only stage (same idea as ``DOD/roberta-dod/dod/nested_init.py`` and the
CLIP ``scripts/sort_clip_dims.py``): every permutation reorders paired
dimensions by their activation variance, so the *full-width* function is
unchanged exactly while the low rank of the representation is packed into the
first prefixes.

  * MLP: hidden units sorted by post-GELU activation variance.
  * Attention: per-head QK channels sorted by var(q) + var(k); V/O channels
    sorted by var(context = A V) (a permutation of the channel basis).
  * UPerNet decoder: shared 512/256-channel spaces sorted by activation
    variance of ``conv_seg`` input.

Nothing is re-fit; the released ``pretrain/dod_sort_init.pth`` is this
order-only checkpoint (``tools/build_dod_init.py``), function-preserving at
full width (measured NMSE ≈1e-7, full-width logit diff 0).
"""
import copy
import json
import time
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class InitConfig:
    do_attn: bool = True
    do_mlp: bool = True
    do_decoder: bool = True       # UPerNet internal-channel nesting
    do_dec_rank: bool = True
    batch_size: int = 2
    device: str = 'cuda'


def perm_basis(C):
    """(H,D,D) permutation basis ordered by descending channel variance."""
    D = C.shape[-1]
    diag = torch.diagonal(C, dim1=-2, dim2=-1)          # (H,D)
    perm = torch.argsort(diag, dim=-1, descending=True, stable=True)
    eye = torch.eye(D, dtype=C.dtype, device=C.device).unsqueeze(0)
    return torch.gather(eye.expand(C.shape[0], D, D), 2,
                        perm.unsqueeze(1).expand(-1, D, -1))


class SwinDODInit:
    """Order-only variance sort for a built mmseg Swin-T + UPerNet model."""

    def __init__(self, model, cfg: InitConfig = None):
        self.cfg = cfg or InitConfig()
        dev = self.cfg.device
        self.model = model.to(dev).eval()
        self.model.requires_grad_(False)
        self.teacher = copy.deepcopy(model).eval()
        self.teacher.requires_grad_(False)
        self.bb = self.model.backbone
        self.tbb = self.teacher.backbone
        self.dims = list(self.bb.num_features)
        self.blocks = [(i, j, blk)
                       for i, st in enumerate(self.bb.stages)
                       for j, blk in enumerate(st.blocks)]
        self.n_blocks = len(self.blocks)
        self.head_dim = self.blocks[0][2].attn.w_msa.embed_dims // \
            self.blocks[0][2].attn.w_msa.num_heads
        self.log = {'config': dict(vars(self.cfg)), 'head_dim': self.head_dim,
                    'blocks': self.n_blocks}

    # ------------------------------------------------------------- helpers
    def _forward_backbone(self, x):
        return self.bb(x)

    def logits(self, net, x):
        with torch.no_grad():
            feats = net.backbone(x)
            out = net.decode_head.forward(feats)
        return out.float()

    # --------------------------------------------------------- rank: MLP
    @torch.no_grad()
    def mlp_order(self, batches):
        acc = [{'s1': 0., 's2': 0., 'n': 0.} for _ in self.blocks]
        hooks = []
        for bi, (_, _, blk) in enumerate(self.blocks):
            act = blk.ffn.layers[0][1]

            def h(mod, inp, out, bi=bi):
                hh = out.double()
                acc[bi]['s1'] = acc[bi]['s1'] + hh.sum((0, 1))
                acc[bi]['s2'] = acc[bi]['s2'] + (hh * hh).sum((0, 1))
                acc[bi]['n'] += float(out.shape[0] * out.shape[1])

            hooks.append(act.register_forward_hook(h))
        for x in batches:
            self._forward_backbone(x.to(self.cfg.device))
        for h in hooks:
            h.remove()
        perms = []
        for a in acc:
            n = max(a['n'], 1.0)
            mean = a['s1'] / n
            var = (a['s2'] / n - mean * mean).clamp_min(0)
            perms.append(torch.argsort(var, descending=True, stable=True))
        self.log['mlp_tokens'] = float(sum(a['n'] for a in acc))
        return perms

    @torch.no_grad()
    def apply_mlp_permutations(self, perms):
        for (_, _, blk), p in zip(self.blocks, perms):
            up = blk.ffn.layers[0][0]
            down = blk.ffn.layers[1]
            up.weight.copy_(up.weight[p].clone())
            up.bias.copy_(up.bias[p].clone())
            down.weight.copy_(down.weight[:, p].clone())

    # -------------------------------------------------- rank: attention
    @torch.no_grad()
    def attention_rank(self, batches):
        H = self.head_dim
        stats = [{'Cqk': torch.zeros(blk.attn.w_msa.num_heads, H, H,
                                     dtype=torch.float64, device=self.cfg.device),
                  'Cvo': torch.zeros(blk.attn.w_msa.num_heads, H, H,
                                     dtype=torch.float64, device=self.cfg.device)}
                 for _, _, blk in self.blocks]
        hooks = []
        for bi, (_, _, blk) in enumerate(self.blocks):
            w = blk.attn.w_msa

            def qkv_hook(mod, inp, out, bi=bi):
                st = stats[bi]
                B, N, _ = out.shape
                nh = out.shape[-1] // (3 * H)
                qkv = out.reshape(B, N, 3, nh, H).double()
                for h in range(nh):
                    q = qkv[:, :, 0, h]
                    k = qkv[:, :, 1, h]
                    st['Cqk'][h] += q.reshape(-1, H).t() @ q.reshape(-1, H) \
                        + k.reshape(-1, H).t() @ k.reshape(-1, H)

            def proj_hook(mod, inp, bi=bi):
                st = stats[bi]
                z = inp[0]
                B, N, _ = z.shape
                nh = z.shape[-1] // H
                zv = z.reshape(B, N, nh, H).double()
                for h in range(nh):
                    zh = zv[:, :, h].reshape(-1, H)
                    st['Cvo'][h] += zh.t() @ zh

            hooks.append(w.qkv.register_forward_hook(qkv_hook))
            hooks.append(w.proj.register_forward_pre_hook(proj_hook))
        for x in batches:
            self._forward_backbone(x.to(self.cfg.device))
        for h in hooks:
            h.remove()

        for bi, (_, _, blk) in enumerate(self.blocks):
            w = blk.attn.w_msa
            nh = w.num_heads
            C = w.embed_dims
            Pqk = perm_basis(stats[bi]['Cqk']).float()
            Pvo = perm_basis(stats[bi]['Cvo']).float()
            with torch.no_grad():
                qkv_w = w.qkv.weight.detach().reshape(3, nh, H, C)
                qkv_b = w.qkv.bias.detach().reshape(3, nh, H)
                qkv_w[0].copy_(torch.einsum('hed,hef->hdf', Pqk, qkv_w[0]))
                qkv_w[1].copy_(torch.einsum('hed,hef->hdf', Pqk, qkv_w[1]))
                qkv_w[2].copy_(torch.einsum('hed,hef->hdf', Pvo, qkv_w[2]))
                qkv_b[0].copy_(torch.einsum('hed,he->hd', Pqk, qkv_b[0]))
                qkv_b[1].copy_(torch.einsum('hed,he->hd', Pqk, qkv_b[1]))
                qkv_b[2].copy_(torch.einsum('hed,he->hd', Pvo, qkv_b[2]))
                w.qkv.weight.copy_(qkv_w.reshape_as(w.qkv.weight))
                w.qkv.bias.copy_(qkv_b.reshape_as(w.qkv.bias))
                proj_w = w.proj.weight.detach().reshape(C, nh, H)
                w.proj.weight.copy_(
                    torch.einsum('che,hed->chd', proj_w, Pvo).reshape_as(w.proj.weight))

    # ------------------------------------------------------ decoder nesting
    def _heads(self):
        heads = []
        if getattr(self.model, 'decode_head', None) is not None:
            heads.append(('dec', self.model.decode_head))
        if getattr(self.model, 'auxiliary_head', None) is not None:
            heads.append(('aux', self.model.auxiliary_head))
        return heads

    @torch.no_grad()
    def _decoder_variance(self, batches):
        """Per-channel activation variance of each head's conv_seg input.

        UPerNet's internal 512/256 channel spaces are produced by
        Conv->BN->ReLU modules and consumed afterwards, i.e. they are
        post-nonlinearity features, so the MLP-style variance ordering applies.
        """
        stats, hooks = {}, []
        for key, head in self._heads():
            C = head.conv_seg.in_channels
            stats[key] = {
                's1': torch.zeros(C, dtype=torch.float64, device=self.cfg.device),
                's2': torch.zeros(C, dtype=torch.float64, device=self.cfg.device),
                'n': 0.0}

            def hook(mod, inp, key=key):
                x = inp[0].double()
                stats[key]['s1'] += x.sum((0, 2, 3))
                stats[key]['s2'] += (x * x).sum((0, 2, 3))
                stats[key]['n'] += float(x.shape[0] * x.shape[2] * x.shape[3])

            hooks.append(head.conv_seg.register_forward_pre_hook(hook))
        for xin in batches:
            x = xin.to(self.cfg.device)
            feats = self.model.backbone(x)
            self.model.decode_head.forward(feats)
            if getattr(self.model, 'auxiliary_head', None) is not None:
                self.model.auxiliary_head.forward(feats)
        for h in hooks:
            h.remove()
        perms = {}
        for key, a in stats.items():
            n = max(a['n'], 1.0)
            mean = a['s1'] / n
            var = (a['s2'] / n - mean * mean).clamp_min(0)
            perms[key] = torch.argsort(var, descending=True, stable=True)
        self.log['decoder_tokens'] = {k: v['n'] for k, v in stats.items()}
        return perms

    @staticmethod
    @torch.no_grad()
    def _perm_out(conv_module, P):
        conv = conv_module.conv
        conv.weight.copy_(conv.weight[P])
        if conv.bias is not None:
            conv.bias.copy_(conv.bias[P])
        bn = getattr(conv_module, 'norm', None)
        if bn is not None and getattr(bn, 'weight', None) is not None:
            bn.weight.copy_(bn.weight[P])
            bn.bias.copy_(bn.bias[P])
            bn.running_mean.copy_(bn.running_mean[P])
            bn.running_var.copy_(bn.running_var[P])

    @staticmethod
    @torch.no_grad()
    def _perm_in(conv, P):
        conv.weight.copy_(conv.weight[:, P])

    @staticmethod
    @torch.no_grad()
    def _perm_in_blocks(conv, P, n_blocks, offset=0):
        """Permute the columns of ``n_blocks`` trailing ``len(P)``-wide blocks."""
        w = conv.weight
        out, inn = w.shape[:2]
        ks = w.shape[2:]
        P = P.to(w.device)
        if offset:
            pre = w[:, :offset]
            blocks = w[:, offset:].view(out, n_blocks, len(P), *ks)
            blocks = blocks[:, :, P].reshape(out, inn - offset, *ks)
            conv.weight.copy_(torch.cat([pre, blocks], dim=1))
        else:
            blocks = w.view(out, n_blocks, len(P), *ks)[:, :, P]
            conv.weight.copy_(blocks.reshape(out, inn, *ks))

    @torch.no_grad()
    def decoder_rank(self, batches):
        """Shared channel permutation of the 512 (decode) / 256 (aux) spaces.

        Producers get output channels (and BN stats) permuted, consumers their
        input columns, so the full-width function is exactly preserved.
        """
        perms = self._decoder_variance(batches)
        dh = self.model.decode_head
        P = perms['dec']
        producers = list(dh.lateral_convs)
        producers += [psp[1] for psp in dh.psp_modules]
        producers += [dh.bottleneck] + list(dh.fpn_convs) + [dh.fpn_bottleneck]
        for cm in producers:
            self._perm_out(cm, P)
        for cm in dh.fpn_convs:
            self._perm_in(cm.conv, P)
        self._perm_in_blocks(dh.fpn_bottleneck.conv, P, 4)
        c = dh.bottleneck.conv.weight.shape[1]
        self._perm_in_blocks(dh.bottleneck.conv, P, 4, offset=c - 4 * len(P))
        self._perm_in(dh.conv_seg, P)
        if 'aux' in perms:
            ah = self.model.auxiliary_head
            Pa = perms['aux']
            self._perm_out(ah.convs[0], Pa)
            self._perm_in(ah.conv_seg, Pa)
        self.log['decoder_rank'] = {k: len(v) for k, v in perms.items()}

    # ------------------------------------------------------------- pipeline
    def rank(self, calib):
        t0 = time.time()
        if self.cfg.do_mlp:
            self.apply_mlp_permutations(self.mlp_order(calib))
        if self.cfg.do_attn:
            self.attention_rank(calib)
        if self.cfg.do_decoder and self.cfg.do_dec_rank:
            self.decoder_rank(calib)
        self.log['rank_seconds'] = round(time.time() - t0, 1)

    @torch.no_grad()
    def drift(self, batches):
        mse, var, cos, mx = 0.0, 0.0, 0.0, 0.0
        for x in batches:
            x = x.to(self.cfg.device)
            a = self.logits(self.model, x)
            b = self.logits(self.teacher, x)
            mse += float(((a - b)**2).mean())
            var += float((b**2).mean())
            cos += float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0))
            mx = max(mx, float((a - b).abs().max()))
        n = max(len(batches), 1)
        return {'logits_mse': mse / n, 'logits_nmse': mse / max(var, 1e-12),
                'logits_cosine': cos / n, 'logits_max_abs': mx}

    @torch.no_grad()
    def feature_drift(self, batches):
        """Backbone stage-output NMSE (the logit drift is hidden by the
        randomly initialized classification heads)."""
        num = [0.0] * 4
        den = [0.0] * 4
        for xin in batches:
            x = xin.to(self.cfg.device)
            a = self.model.backbone(x)
            b = self.teacher.backbone(x)
            for i, (u, v) in enumerate(zip(a, b)):
                num[i] += float(((u - v)**2).sum())
                den[i] += float((v**2).sum())
        return {f'stage{i}': num[i] / max(den[i], 1e-30) for i in range(4)}

    def run(self, calib, heldout):
        self.rank(calib)
        self.log['drift_after_rank'] = self.drift(heldout)
        self.log['feature_drift_after_rank'] = self.feature_drift(heldout)
        return self.model, self.log
