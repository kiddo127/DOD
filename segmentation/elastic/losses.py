"""Losses used by the elastic training loop.

Task loss follows mmseg's default CE exactly (mean over all pixels, including
ignored ones, ignore_index=255) but uses the sum/numel form so ``fast_loss``
semantics are preserved.  Distillation terms are computed at the native logits
resolution (H/4, W/4) to avoid 16x150x512x512 soft-label tensors.
"""
import torch
import torch.nn.functional as F

__all__ = ["stack_gt", "ce_at_gt", "soft_ce_native", "kd_native"]


def stack_gt(data_samples):
    return torch.stack([s.gt_sem_seg.data
                        for s in data_samples]).squeeze(1).long()


def ce_at_gt(logits, gt, ignore_index=255):
    up = F.interpolate(
        logits, size=gt.shape[-2:], mode='bilinear', align_corners=False)
    return F.cross_entropy(
        up, gt, reduction='sum', ignore_index=ignore_index) / gt.numel()


def soft_ce_native(student_logits, teacher_probs):
    """US-Net in-place distillation: CE against max-width soft labels."""
    return -(teacher_probs *
             F.log_softmax(student_logits, dim=1)).sum(1).mean()


def kd_native(student_logits, teacher_logits, temperature=4.0):
    """Per-pixel KL distillation at the native logits resolution."""
    p_s = F.log_softmax(student_logits / temperature, dim=1)
    p_t = F.softmax(teacher_logits.detach() / temperature, dim=1)
    kl = F.kl_div(p_s, p_t, reduction='sum') / student_logits.numel()
    return kl * (temperature**2)
