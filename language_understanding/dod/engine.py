"""Shared train/eval loops."""

import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR

from .metrics import compute_metrics, predictions_from_logits


def build_optimizer(model, lr: float, weight_decay: float):
    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight")
    decay, no_decay_params = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if any(nd in name for nd in no_decay):
            no_decay_params.append(param)
        else:
            decay.append(param)
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ],
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
    )


def build_scheduler(optimizer, total_steps: int, warmup_steps: int = 0):
    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 1.0 - progress)

    return LambdaLR(optimizer, lr_lambda)


def task_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    if logits.shape[-1] > 1:
        return F.cross_entropy(logits, labels.long())
    return F.mse_loss(logits.squeeze(-1), labels.float())


def train_epoch(model, loader, optimizer, scheduler, device, max_norm=1.0, bf16=False,
                max_batches=None, anchor_fn=None, step_offset=0):
    model.train()
    total_loss, n_batches = 0.0, 0
    start = time.time()
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        if anchor_fn is not None and hasattr(model, "dod_state"):
            anchor_fn(step_offset + i)
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        labels = batch.pop("labels")

        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            logits = model(**batch).logits
            loss = task_loss(logits, labels)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad(set_to_none=True)

        total_loss += loss.item()
        n_batches += 1
    return {
        "loss": total_loss / max(1, n_batches),
        "steps": n_batches,
        "seconds": time.time() - start,
    }


@torch.no_grad()
def evaluate(model, loader, metric: str, device, bf16=False, max_batches=None):
    was_training = model.training
    model.eval()
    logits_all, labels_all = [], []
    total_loss, n_batches = 0.0, 0
    start = time.time()
    for i, batch in enumerate(loader):
        if max_batches is not None and i >= max_batches:
            break
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        labels = batch.pop("labels")
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            logits = model(**batch).logits
            loss = task_loss(logits, labels)
        logits_all.append(logits.float().cpu().numpy())
        labels_all.append(labels.cpu().numpy())
        total_loss += loss.item()
        n_batches += 1

    logits = np.concatenate(logits_all, axis=0)
    labels = np.concatenate(labels_all, axis=0)
    metrics = compute_metrics(metric, predictions_from_logits(logits), labels)
    metrics["loss"] = total_loss / max(1, n_batches)
    metrics["seconds"] = time.time() - start
    if was_training:
        model.train()
    return metrics
