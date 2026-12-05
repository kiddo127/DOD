"""Build, patch and checkpoint OpenCLIP CLIP models for DOD training."""

from __future__ import annotations

import json
import os

import torch

from .attention import DODMultiheadAttention
from .linear import DODLinear
from .width import DODWidth, TowerWidth

DOD_META = "dod_config.json"


def load_openai_clip(weights_path: str, device: str = "cpu"):
    from open_clip.openai import load_openai_model

    if not os.path.isfile(weights_path):
        raise FileNotFoundError(weights_path)
    return load_openai_model(weights_path, precision="fp32", device=device)


def _sample_width_hook(module, args):
    module.dod_width.prepare_forward(module.training)


def _patch_blocks(blocks, tower: TowerWidth) -> None:
    for block in blocks:
        block.attn = DODMultiheadAttention(block.attn, tower)
        block.mlp[0] = DODLinear(block.mlp[0], tower, "ffn_in")
        block.mlp[2] = DODLinear(block.mlp[2], tower, "ffn_out")


def patch_model(
    model,
    kernel_ratio: float = 0.25,
    fixed_width: int | None = None,
    seed: int = 42,
):
    vis_blocks = model.visual.transformer.resblocks
    txt_blocks = model.transformer.resblocks
    head_dim = vis_blocks[0].attn.head_dim
    if txt_blocks[0].attn.head_dim != head_dim:
        raise ValueError("vision and text head_dim differ; shared width is ambiguous")

    dod_width = DODWidth(
        head_dim=head_dim,
        kernel_ratio=kernel_ratio,
        fixed_width=fixed_width,
        seed=seed,
    )
    vis_tower = TowerWidth(dod_width, vis_blocks[0].attn.num_heads)
    txt_tower = TowerWidth(dod_width, txt_blocks[0].attn.num_heads)
    _patch_blocks(vis_blocks, vis_tower)
    _patch_blocks(txt_blocks, txt_tower)

    model.dod_width = dod_width
    model.dod_towers = (vis_tower, txt_tower)
    model._dod_hook = model.register_forward_pre_hook(_sample_width_hook)
    return model


def build_model(
    method: str,
    weights_path: str,
    device: str | torch.device = "cuda",
    kernel_ratio: float = 0.25,
    fixed_width: int | None = None,
    seed: int = 42,
):
    model = load_openai_clip(weights_path, device="cpu")
    if method == "dod":
        patch_model(
            model, kernel_ratio=kernel_ratio, fixed_width=fixed_width, seed=seed,
        )
    elif method != "baseline":
        raise ValueError(f"unknown method {method}")
    return model.to(device)


def set_fixed_width(model, width: int | None) -> None:
    state = getattr(model, "dod_width", None)
    if state is None:
        raise RuntimeError("model is not DOD-patched")
    state.set_fixed_width(width)


def checkpoint_meta(model, method: str, **extra) -> dict:
    state = getattr(model, "dod_width", None)
    meta = {
        "method": method,
        "kernel_ratio": getattr(state, "kernel_ratio", None),
        "head_dim": getattr(state, "head_dim", None),
        "core_width": state.core_width() if state is not None else None,
        "full_width": getattr(state, "head_dim", None),
        **extra,
    }
    vis, txt = model.dod_towers if state is not None else (None, None)
    meta["vision_heads"] = vis.num_heads if vis is not None else None
    meta["text_heads"] = txt.num_heads if txt is not None else None
    return meta


def save_checkpoint(model, path: str, **payload) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"model": model.state_dict(), **payload}, path)


def load_model_state(model, state) -> None:
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")


def write_meta(path: str, meta: dict) -> None:
    with open(path, "w") as f:
        json.dump(meta, f, indent=2)
