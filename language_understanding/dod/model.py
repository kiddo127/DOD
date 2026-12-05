"""Build / patch / load DOD-RoBERTa models.

Patching keeps the exact HF state_dict layout, so a DOD checkpoint can be
loaded into a plain ``AutoModelForSequenceClassification`` (full width) and a
plain checkpoint can be evaluated post-hoc as a DOD model.
"""

import json
import os
from typing import Optional

import torch
from transformers import AutoConfig, AutoModelForSequenceClassification

from .attention import DODSelfAttention
from .linear import DODLinear
from .width import DODWidthState

DOD_META = "dod_config.json"
WEIGHTS = "pytorch_model.bin"


def build_plain_model(model_name: str, num_labels: int, local_files_only: bool = True, attn_impl: str = "eager"):
    config = AutoConfig.from_pretrained(model_name, local_files_only=local_files_only)
    config._attn_implementation = attn_impl
    config.num_labels = num_labels
    return AutoModelForSequenceClassification.from_pretrained(
        model_name, config=config, local_files_only=local_files_only
    )


def _sample_width_hook(module, args):
    module.dod_state.prepare_forward(module.training)


def _hub_permute_tensor(w: torch.Tensor, heads: int, head_dim: int, *, rows: bool,
                        inverse: bool) -> torch.Tensor:
    """Re-layout q/k/v rows (rows=True) or attn-out columns between HF's
    head-major order (h*hd + d) and the 'hub' dim-major order (d*H + h)."""
    if rows:
        shape = (-1, w.shape[-1]) if w.dim() > 1 else (w.shape[0],)
        if inverse:  # hub -> HF
            return w.view(head_dim, heads, *shape[1:]).transpose(0, 1).reshape(w.shape)
        return w.view(heads, head_dim, *shape[1:]).transpose(0, 1).reshape(w.shape)
    if inverse:  # hub -> HF
        return w.view(w.shape[0], head_dim, heads).transpose(1, 2).reshape(w.shape)
    return w.view(w.shape[0], heads, head_dim).transpose(1, 2).reshape(w.shape)


def permute_state_dict(sd: dict, config, inverse: bool = False) -> dict:
    """Convert a state dict between HF (head-major) and hub (dim-major) layout.

    ``inverse=False``: HF -> hub.  ``inverse=True``: hub -> HF.
    """
    heads = config.num_attention_heads
    head_dim = config.hidden_size // heads
    out = dict(sd)
    for i in range(config.num_hidden_layers):
        base = f"roberta.encoder.layer.{i}"
        for name in ("query", "key", "value"):
            key = f"{base}.attention.self.{name}"
            if f"{key}.weight" in sd:
                out[f"{key}.weight"] = _hub_permute_tensor(
                    sd[f"{key}.weight"], heads, head_dim, rows=True, inverse=inverse
                )
                out[f"{key}.bias"] = _hub_permute_tensor(
                    sd[f"{key}.bias"], heads, head_dim, rows=True, inverse=inverse
                )
        key = f"{base}.attention.output.dense.weight"
        if key in sd:
            out[key] = _hub_permute_tensor(sd[key], heads, head_dim, rows=False, inverse=inverse)
    return out


def patch_model(model, state: DODWidthState):
    for layer in model.roberta.encoder.layer:
        layer.attention.self = DODSelfAttention(layer.attention.self, state)
        layer.attention.output.dense = DODLinear(
            layer.attention.output.dense, state, "attn_out"
        )
        layer.intermediate.dense = DODLinear(layer.intermediate.dense, state, "ffn_in")
        layer.output.dense = DODLinear(layer.output.dense, state, "ffn_out")

    model.dod_state = state
    model._dod_pre_hook = model.register_forward_pre_hook(_sample_width_hook)
    return model


def build_dod_model(
    model_name: str,
    num_labels: int,
    kernel_ratio: float = 0.25,
    attn_impl: str = "eager",
    seed: int = 42,
    fixed_width: Optional[int] = None,
    local_files_only: bool = True,
    layout: str = "headmajor",
):
    model = build_plain_model(model_name, num_labels, local_files_only=local_files_only)
    config = model.config
    head_dim = config.hidden_size // config.num_attention_heads
    state = DODWidthState(
        kernel_ratio=kernel_ratio,
        head_dim=head_dim,
        num_heads=config.num_attention_heads,
        fixed_width=fixed_width,
        seed=seed,
        attn_impl=attn_impl,
        layout=layout,
    )
    model = patch_model(model, state)
    if layout == "hub":
        model.load_state_dict(permute_state_dict(model.state_dict(), config), strict=True)
    return model


def set_fixed_width(model, width: Optional[int]):
    model.dod_state.fixed_width = width
    model.dod_state.head_width = width if width is not None else model.dod_state.head_dim


def save_checkpoint(model, out_dir: str, model_name: str, method: str, **meta):
    os.makedirs(out_dir, exist_ok=True)
    state_dict = model.state_dict()
    state = getattr(model, "dod_state", None)
    if state is not None and state.layout == "hub":  # always store the HF layout
        state_dict = permute_state_dict(state_dict, model.config, inverse=True)
    torch.save(state_dict, os.path.join(out_dir, WEIGHTS))
    model.config.save_pretrained(out_dir)
    info = {
        "model_name": model_name,
        "method": method,
        "kernel_ratio": getattr(state, "kernel_ratio", None),
        "attn_impl": getattr(state, "attn_impl", None),
        "layout": getattr(state, "layout", None),
        "head_dim": getattr(state, "head_dim", None),
        "num_heads": getattr(state, "num_heads", None),
        **meta,
    }
    with open(os.path.join(out_dir, DOD_META), "w") as f:
        json.dump(info, f, indent=2)


def checkpoint_meta(ckpt_dir: str) -> dict:
    path = os.path.join(ckpt_dir, DOD_META)
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {}


def load_dod_checkpoint(
    ckpt_dir: str,
    num_labels: int,
    kernel_ratio: Optional[float] = None,
    attn_impl: Optional[str] = None,
    fixed_width: Optional[int] = None,
    method: str = "dod",
    layout: Optional[str] = None,
):
    """Load a checkpoint as a DOD model.

    ``method="dod"`` uses the checkpoint’s own kernel_ratio; ``method="baseline"``
    still patches the plain checkpoint (post-hoc DOD) with ``kernel_ratio``.
    """
    meta = checkpoint_meta(ckpt_dir)
    model_name = meta.get("model_name", "roberta-base")
    kr = kernel_ratio if kernel_ratio is not None else (meta.get("kernel_ratio") or 0.25)
    impl = attn_impl or meta.get("attn_impl") or "eager"
    lay = layout or meta.get("layout") or "headmajor"
    model = build_dod_model(
        model_name,
        num_labels=num_labels,
        kernel_ratio=float(kr),
        attn_impl=impl,
        fixed_width=fixed_width,
        layout=lay,
    )
    state_dict = torch.load(os.path.join(ckpt_dir, WEIGHTS), map_location="cpu")
    if lay == "hub":
        state_dict = permute_state_dict(state_dict, model.config)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"checkpoint mismatch: missing={missing} unexpected={unexpected}")
    return model, meta
