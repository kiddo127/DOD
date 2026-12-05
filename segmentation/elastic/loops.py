"""Elastic training step + hooks (installed on a built mmengine Runner model)."""
import types

import torch
import torch.nn.functional as F
from mmengine.hooks import Hook

from .context import full_config, set_subnet
from .losses import ce_at_gt, kd_native, soft_ce_native, stack_gt
from .subnets import is_full, sample_configs

__all__ = ["install_elastic_train_step", "ElasticIterHook", "FullWidthHook"]

_DEFAULTS = dict(
    method="snn",
    seed=42,
    aux_weight=0.4,
    ignore_index=255,
    kd_ratio=1.0,
    kd_lambda=0.5,
    kd_t=4.0,
    w_min=0.25,
    num_sample=4,
    widths="0.25,0.5,0.75,1.0",
    matformer_scales="0.125,0.25,0.5,1.0",
    fjord_p="0.2,0.4,0.6,0.8,1.0",
    fjord_continuous=False,
    prog_iters=0,
)


def _elastic_train_step(self, data, optim_wrapper):
    ecfg = self._elastic_cfg
    method = ecfg["method"]

    data = self.data_preprocessor(data, True)
    imgs = data["inputs"]
    samples = data["data_samples"]
    gt = stack_gt(samples)

    it = getattr(self, "_elastic_iter", 0)
    subnets = sample_configs(ecfg, it)
    n = len(subnets)

    # FjORD needs a separate no-grad teacher pass (the sampled subnet list does
    # not necessarily contain p=1).  US-Net / OFA reuse their first (max-width)
    # subnet as teacher.
    teacher = None
    if method == "fjord" and any(not is_full(s) for s in subnets):
        set_subnet(full_config())
        with torch.no_grad():
            teacher = self.decode_head.forward(self.backbone(imgs)).detach()

    optim_wrapper.zero_grad()
    sum_total = 0.0
    sum_ce = 0.0
    sum_aux = 0.0
    teacher_probs = None

    for j, sc in enumerate(subnets):
        set_subnet(sc)
        feats = self.backbone(imgs)
        logits = self.decode_head.forward(feats)
        aux_logits = self.auxiliary_head.forward(feats)

        loss_ce = ce_at_gt(logits, gt, ecfg["ignore_index"])
        loss_aux = ce_at_gt(aux_logits, gt, ecfg["ignore_index"])

        if method == "usnet" and j == 0:
            teacher_probs = F.softmax(logits.detach(), dim=1)
        if method == "ofa" and j == 0:
            teacher = logits.detach()

        if method == "usnet" and j > 0:
            loss_main = soft_ce_native(logits, teacher_probs)
        elif method == "ofa" and j > 0:
            loss_main = loss_ce + ecfg["kd_ratio"] * kd_native(
                logits, teacher, ecfg["kd_t"])
        elif method == "fjord" and teacher is not None and not is_full(sc):
            loss_main = (1.0 - ecfg["kd_lambda"]) * loss_ce \
                + ecfg["kd_lambda"] * kd_native(logits, teacher, ecfg["kd_t"])
        else:
            loss_main = loss_ce

        total = loss_main + ecfg["aux_weight"] * loss_aux
        optim_wrapper.backward(total / n)

        sum_total += float(total.detach())
        sum_ce += float(loss_ce.detach())
        sum_aux += float(loss_aux.detach())

    optim_wrapper.step()
    set_subnet(full_config())

    return {
        "loss": sum_total / n,
        "decode.loss_ce": sum_ce / n,
        "aux.loss_ce": sum_aux / n,
        "n_subnets": float(n),
    }


def install_elastic_train_step(model, ecfg, max_iters=0):
    cfg = dict(_DEFAULTS)
    cfg.update({k: v for k, v in dict(ecfg).items()})
    if not cfg.get("prog_iters"):
        cfg["prog_iters"] = max(1, int(0.6 * max_iters)) if max_iters else 0
    model._elastic_cfg = cfg
    model._elastic_iter = 0
    model.train_step = types.MethodType(_elastic_train_step, model)
    return cfg


class ElasticIterHook(Hook):
    """Expose the global iteration index to the elastic sampler."""

    def before_train_iter(self, runner, batch_idx, data_batch=None):
        runner.model._elastic_iter = batch_idx


class FullWidthHook(Hook):
    """Always validate/test at full width."""

    def before_train(self, runner):
        set_subnet(full_config())

    def before_val(self, runner):
        set_subnet(full_config())

    def before_test(self, runner):
        set_subnet(full_config())
