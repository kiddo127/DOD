"""Training / evaluation loops for the elastic supernet."""

import json
import math
import os

import torch
import torch.nn.functional as F

import utils
from engine import evaluate

from .subnets import eval_grid, full_config, sample_configs

__all__ = ["train_one_epoch_elastic", "evaluate_subnets", "soft_ce", "kd_kl", "task_loss"]


def unwrap(model):
    return model.module if hasattr(model, "module") else model


def task_loss(criterion, outputs, targets):
    """CE for hard labels, soft-target CE for mixup probabilities."""
    if targets.dim() > 1:
        return -(targets * F.log_softmax(outputs.float(), dim=-1)).sum(-1).mean()
    return criterion(outputs, targets)


def soft_ce(outputs, soft_targets):
    """In-place distillation loss (US-Net): CE against max-width soft labels."""
    return -(soft_targets * F.log_softmax(outputs.float(), dim=-1)).sum(-1).mean()


def kd_kl(student_logits, teacher_logits, temperature=4.0):
    p_s = F.log_softmax(student_logits.float() / temperature, dim=-1)
    p_t = F.log_softmax(teacher_logits.detach().float() / temperature, dim=-1)
    return F.kl_div(p_s, p_t, log_target=True, reduction="batchmean") * (temperature ** 2)


def _autocast(device, enabled):
    if hasattr(torch, "autocast"):
        return torch.autocast(device_type=device.type, enabled=enabled)
    return torch.cuda.amp.autocast(enabled=enabled)


def train_one_epoch_elastic(model, criterion, data_loader, optimizer, device, epoch,
                            loss_scaler, max_norm=0, model_ema=None, mixup_fn=None,
                            args=None, set_training_mode=True, max_iter=0,
                            raw_model=None):
    # ``model`` may be a torch.compile wrapper; the raw module owns set_subnet,
    # parameters, EMA and checkpoint state.
    raw = raw_model if raw_model is not None else unwrap(model)
    model.train(set_training_mode)
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter("lr", utils.SmoothedValue(window_size=1, fmt="{value:.6f}"))
    metric_logger.add_meter("loss_max", utils.SmoothedValue(window_size=20, fmt="{value:.3f}"))
    header = "Epoch: [{}]".format(epoch)
    print_freq = 10
    use_amp = device.type == "cuda"
    method = args.elastic_method
    # Fjord "substeps": reuse one loaded batch for several optimizer updates with
    # different p. Per-update compute is unchanged (teacher is recomputed each
    # update, so total FLOPs match a plain Fjord run); only data loading is
    # amortized, and epochs/updates/LR schedule stay as budgeted.
    substeps = 1
    if method == "fjord":
        substeps = max(1, int(getattr(args, "fjord_substeps", 1)))
    # timm's NativeScaler wraps a torch GradScaler; use the inner one for
    # multi-backward accumulation (older timm versions do not expose the helpers).
    grad_scaler = getattr(loss_scaler, "_scaler", loss_scaler)

    for it, (samples, targets) in enumerate(metric_logger.log_every(data_loader, print_freq, header)):
        samples = samples.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        if mixup_fn is not None:
            samples, targets = mixup_fn(samples, targets)
        if getattr(args, "bce_loss", False):
            targets = targets.gt(0.0).type(targets.dtype)

        # ``substeps`` > 1 only for Fjord: each iteration of this inner loop is a
        # complete optimizer update (own subnet sample, teacher forward, backward)
        # on the same batch, so per-update FLOPs and the update count per epoch
        # are unchanged while the batch is loaded once.
        for sub in range(substeps):
            optimizer.zero_grad()
            cfgs = sample_configs(args, epoch, it * substeps + sub)
            n = len(cfgs)

            # ---- teacher forward for Fjord (always the p=1 full model)
            teacher_logits = None
            if method == "fjord" and any(c.embed_mult < 1.0 - 1e-9 for c in cfgs):
                raw.set_subnet(full_config())
                with torch.no_grad(), _autocast(device, use_amp):
                    teacher_logits = model(samples).detach()

            teacher_probs = None
            loss_values = []
            for j, cfg in enumerate(cfgs):
                raw.set_subnet(cfg)
                with _autocast(device, use_amp):
                    outputs = model(samples)

                if method == "usnet" and j > 0:
                    loss = soft_ce(outputs, teacher_probs)
                elif method == "ofa" and j > 0:
                    loss = task_loss(criterion, outputs, targets) \
                           + args.kd_ratio * kd_kl(outputs, teacher_logits, args.kd_t)
                elif method == "fjord" and teacher_logits is not None and cfg.embed_mult < 1.0 - 1e-9:
                    loss = (1.0 - args.kd_lambda) * task_loss(criterion, outputs, targets) \
                           + args.kd_lambda * kd_kl(outputs, teacher_logits, args.kd_t)
                else:
                    loss = task_loss(criterion, outputs, targets)

                if method == "usnet" and j == 0:
                    teacher_probs = F.softmax(outputs.detach().float(), dim=-1)
                if method == "ofa" and j == 0:
                    teacher_logits = outputs.detach()

                grad_scaler.scale(loss / n).backward()
                loss_values.append(loss.item())

            if grad_scaler.is_enabled():
                grad_scaler.unscale_(optimizer)
            if max_norm and max_norm > 0:
                torch.nn.utils.clip_grad_norm_(raw.parameters(), max_norm)
            grad_scaler.step(optimizer)
            grad_scaler.update()

            if model_ema is not None:
                model_ema.update(raw)

            loss_value = sum(loss_values) / len(loss_values)
            if not math.isfinite(loss_value):
                print("Loss is {}, stopping training".format(loss_value))
                raise SystemExit(1)

            metric_logger.update(loss=loss_value)
            metric_logger.update(loss_max=loss_values[0])
            metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        if max_iter and (it + 1) >= max_iter:
            break

    raw.set_subnet(full_config())
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate_subnets(data_loader, model, device, grid=None, args=None, json_path=None):
    """Evaluate each subnet in ``grid`` and (optionally) dump a JSON report."""
    raw = unwrap(model)
    if grid is None:
        grid = eval_grid(args.elastic_method, args)

    results = {}
    for cfg in grid:
        raw.set_subnet(cfg)
        stats = evaluate(data_loader, model, device)
        key = cfg.key()
        results[key] = {
            "label": cfg.label,
            "embed_mult": cfg.embed_mult,
            "mlp_mult": cfg.mlp_mult,
            "head_mult": cfg.head_mult,
            "round_mode": cfg.round_mode,
            "active_params": raw.active_params(cfg),
            "acc1": stats["acc1"],
            "acc5": stats["acc5"],
            "loss": stats.get("loss"),
        }
        print(f"[subnet] {cfg.label or key:<18s} "
              f"params={results[key]['active_params'] / 1e6:6.2f}M "
              f"acc@1={stats['acc1']:.2f} acc@5={stats['acc5']:.2f}")

    raw.set_subnet(full_config())

    if json_path and utils.is_main_process():
        os.makedirs(os.path.dirname(json_path), exist_ok=True)
        with open(json_path, "w") as f:
            json.dump(results, f, indent=2)
        print(f"[subnet] wrote {json_path}")
    return results
