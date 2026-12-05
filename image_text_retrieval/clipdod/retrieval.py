"""Bidirectional image-text retrieval metrics (Karpathy evaluation)."""

from __future__ import annotations

import torch

from .data import (
    EvalImageDataset,
    EvalTextDataset,
    build_eval_transform,
    tokenize_captions,
)
from .model import set_fixed_width


def _prepare_width(model) -> None:
    """encode_image/encode_text call the towers directly, bypassing CLIP's
    top-level forward hook; set the width explicitly before encoding."""
    state = getattr(model, "dod_width", None)
    if state is not None:
        state.prepare_forward(model.training)


@torch.no_grad()
def encode_images(model, loader, device) -> torch.Tensor:
    _prepare_width(model)
    features = []
    for images, _ in loader:
        features.append(model.encode_image(images.to(device), normalize=True))
    return torch.cat(features, dim=0)


@torch.no_grad()
def encode_texts(model, loader, tokenizer, device) -> torch.Tensor:
    _prepare_width(model)
    features = []
    for captions in loader:
        tokens = tokenize_captions(tokenizer, captions).to(device)
        features.append(model.encode_text(tokens, normalize=True))
    return torch.cat(features, dim=0)


def _recall_i2t(image_features: torch.Tensor, text_features: torch.Tensor, caps: int, ks, chunk: int = 512):
    n = image_features.shape[0]
    maxk = min(max(ks), text_features.shape[0])
    hits = {k: 0.0 for k in ks}
    ranks = []
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        sim = image_features[start:end] @ text_features.t()
        top = sim.topk(maxk, dim=1).indices
        positive = torch.arange(start, end, device=sim.device)[:, None] * caps
        rel = top - positive
        is_hit = (rel >= 0) & (rel < caps)
        for k in ks:
            hits[k] += is_hit[:, : min(k, maxk)].any(dim=1).sum().item()
        # rank of the best positive caption
        rows = torch.arange(start, end, device=sim.device)
        pos_idx = rows[:, None] * caps + torch.arange(caps, device=sim.device)[None, :]
        best = sim.gather(1, pos_idx).amax(dim=1)
        ranks.append((sim > best[:, None]).sum(dim=1) + 1)
    return {k: v / n for k, v in hits.items()}, torch.cat(ranks).float().median().item()


def _recall_t2i(image_features: torch.Tensor, text_features: torch.Tensor, caps: int, ks, chunk: int = 512):
    n_txt = text_features.shape[0]
    maxk = min(max(ks), image_features.shape[0])
    hits = {k: 0.0 for k in ks}
    ranks = []
    for start in range(0, n_txt, chunk):
        end = min(n_txt, start + chunk)
        sim = text_features[start:end] @ image_features.t()
        top = sim.topk(maxk, dim=1).indices
        gt = (torch.arange(start, end, device=sim.device) // caps)[:, None]
        is_hit = top == gt
        for k in ks:
            hits[k] += is_hit[:, : min(k, maxk)].any(dim=1).sum().item()
        gt_score = sim.gather(1, gt)
        ranks.append((sim > gt_score).sum(dim=1) + 1)
    return {k: v / n_txt for k, v in hits.items()}, torch.cat(ranks).float().median().item()


def retrieval_metrics(image_features, text_features, caps: int = 5, ks=(1, 5, 10)) -> dict:
    i2t, i2t_med = _recall_i2t(image_features, text_features, caps, ks)
    t2i, t2i_med = _recall_t2i(image_features, text_features, caps, ks)
    out = {f"i2t_r{k}": v * 100.0 for k, v in i2t.items()}
    out.update({f"t2i_r{k}": v * 100.0 for k, v in t2i.items()})
    out["i2t_rsum"] = sum(out[f"i2t_r{k}"] for k in ks)
    out["t2i_rsum"] = sum(out[f"t2i_r{k}"] for k in ks)
    out["rsum"] = out["i2t_rsum"] + out["t2i_rsum"]
    out["i2t_median_rank"] = i2t_med
    out["t2i_median_rank"] = t2i_med
    return out


def build_eval_loaders(items, image_root, batch_size=256, workers=8):
    from torch.utils.data import DataLoader

    transform = build_eval_transform()
    image_ds = EvalImageDataset(items, image_root, transform)
    text_ds = EvalTextDataset(items)
    image_loader = DataLoader(
        image_ds, batch_size=batch_size, shuffle=False, num_workers=workers,
        pin_memory=True, persistent_workers=workers > 0,
    )
    text_loader = DataLoader(
        text_ds, batch_size=batch_size * 5, shuffle=False, num_workers=workers,
        pin_memory=True, persistent_workers=workers > 0,
    )
    return image_loader, text_loader


def evaluate_loaders(model, image_loader, text_loader, tokenizer, device, width=None, caps=5) -> dict:
    was_training = model.training
    model.eval()
    if width is not None:
        set_fixed_width(model, width)
    image_features = encode_images(model, image_loader, device).float()
    text_features = encode_texts(model, text_loader, tokenizer, device).float()
    metrics = retrieval_metrics(image_features, text_features, caps=caps)
    if width is not None:
        set_fixed_width(model, None)
    if was_training:
        model.train()
    return metrics
