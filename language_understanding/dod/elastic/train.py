"""Multi-subnet training / evaluation for the elastic-width methods.

One optimizer step per batch, exactly like ``DOD/deit/elastic/train.py``:
each subnet has its own forward/backward and the losses are scaled by 1/n.
"""

import time

import torch
import torch.nn.functional as F

from dod.engine import evaluate, task_loss

from .configs import full_config, sample_configs
from .model import active_params, full_width, set_config


def soft_ce(outputs, soft_targets):
    return -(soft_targets * F.log_softmax(outputs.float(), dim=-1)).sum(-1).mean()


def kd_kl(student_logits, teacher_logits, temperature=4.0):
    p_s = F.log_softmax(student_logits.float() / temperature, dim=-1)
    p_t = F.log_softmax(teacher_logits.detach().float() / temperature, dim=-1)
    return F.kl_div(p_s, p_t, log_target=True, reduction="batchmean") * (temperature ** 2)


def _distill_mse(student, teacher):
    return F.mse_loss(student.squeeze(-1), teacher.detach().squeeze(-1))


def train_epoch_elastic(model, loader, optimizer, scheduler, device, method, args, epoch,
                        bf16=False, max_norm=1.0, max_batches=None):
    model.train()
    total_loss, n_batches = 0.0, 0
    start = time.time()
    regression = model.config.num_labels == 1

    for it, batch in enumerate(loader):
        if max_batches is not None and it >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        labels = batch.pop("labels")

        cfgs = sample_configs(method, epoch, it, args)
        n = len(cfgs)

        teacher_logits = None
        teacher_probs = None

        # FjORD: full-width teacher (no grad) when the sampled p < 1
        if method == "fjord" and any(c.embed_mult < 1.0 - 1e-9 for c in cfgs):
            set_config(model, full_config())
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                teacher_logits = model(**batch).logits.detach()

        optimizer.zero_grad(set_to_none=True)
        loss_values = []
        for j, cfg in enumerate(cfgs):
            set_config(model, cfg)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
                logits = model(**batch).logits

                if method == "usnet" and j > 0:
                    if regression:
                        loss = _distill_mse(logits, teacher_logits)
                    else:
                        loss = soft_ce(logits, teacher_probs)
                elif method == "ofa" and j > 0:
                    if regression:
                        loss = task_loss(logits, labels) + args.kd_ratio * _distill_mse(logits, teacher_logits)
                    else:
                        loss = task_loss(logits, labels) + args.kd_ratio * kd_kl(logits, teacher_logits, args.kd_t)
                elif method == "fjord" and teacher_logits is not None and cfg.embed_mult < 1.0 - 1e-9:
                    if regression:
                        loss = ((1.0 - args.kd_lambda) * task_loss(logits, labels)
                                + args.kd_lambda * _distill_mse(logits, teacher_logits))
                    else:
                        loss = ((1.0 - args.kd_lambda) * task_loss(logits, labels)
                                + args.kd_lambda * kd_kl(logits, teacher_logits, args.kd_t))
                else:
                    loss = task_loss(logits, labels)

            if method == "usnet" and j == 0:
                teacher_probs = F.softmax(logits.detach().float(), dim=-1)
                teacher_logits = logits.detach()
            if method == "ofa" and j == 0:
                teacher_logits = logits.detach()

            (loss / n).backward()
            loss_values.append(loss.item())

        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        total_loss += sum(loss_values) / len(loss_values)
        n_batches += 1

    full_width(model)
    return {
        "loss": total_loss / max(1, n_batches),
        "steps": n_batches,
        "seconds": time.time() - start,
    }


@torch.no_grad()
def evaluate_configs(model, loader, metric, device, grid, bf16=False):
    results = []
    for cfg in grid:
        set_config(model, cfg)
        metrics = evaluate(model, loader, metric, device, bf16=bf16)
        metrics.update({
            "label": cfg.label,
            "config": cfg.as_dict(),
            "active_params": active_params(model, cfg),
        })
        results.append(metrics)
    full_width(model)
    return results
