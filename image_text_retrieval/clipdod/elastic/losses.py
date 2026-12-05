"""CLIP task loss and in-batch contrastive distillation for elastic subnets."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def contrastive_logits(image_features, text_features, logit_scale):
    return (
        logit_scale * image_features @ text_features.t(),
        logit_scale * text_features @ image_features.t(),
    )


def task_loss(logits_per_image, logits_per_text):
    labels = torch.arange(logits_per_image.shape[0], device=logits_per_image.device)
    return (
        F.cross_entropy(logits_per_image, labels)
        + F.cross_entropy(logits_per_text, labels)
    ) / 2


def soft_ce(student_logits, teacher_probs):
    return -(teacher_probs * F.log_softmax(student_logits.float(), dim=-1)).sum(-1).mean()


def kd_kl(student_logits, teacher_logits, temperature: float = 4.0):
    p_s = F.log_softmax(student_logits.float() / temperature, dim=-1)
    p_t = F.log_softmax(teacher_logits.detach().float() / temperature, dim=-1)
    return F.kl_div(p_s, p_t, log_target=True, reduction="batchmean") * (temperature ** 2)


def symmetric_soft_ce(student_i, student_t, teacher_i, teacher_t):
    return 0.5 * (soft_ce(student_i, teacher_i) + soft_ce(student_t, teacher_t))


def symmetric_kd(student_i, student_t, teacher_i, teacher_t, temperature: float = 4.0):
    return 0.5 * (
        kd_kl(student_i, teacher_i, temperature)
        + kd_kl(student_t, teacher_t, temperature)
    )
