"""Width-sliced self-attention for DOD-RoBERTa.

Semantics follow the reference DeiT DOD attention:

* q/k/v outputs are sliced to the per-head prefix ``width`` (shared mask),
* attention scale stays ``original_head_dim ** -0.5`` (NOT recomputed for the
  sliced head dim) -- DOD keeps the original scale,
* the output projection takes the same per-head mask on its input columns.

Two numerically equivalent computation paths are provided:
``eager`` (matmul + masked softmax, the reference) and ``sdpa``
(``F.scaled_dot_product_attention``), selected via ``DODWidthState.attn_impl``.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .width import DODWidthState


class DODSelfAttention(nn.Module):
    def __init__(self, orig: nn.Module, state: DODWidthState):
        super().__init__()
        self.query = orig.query
        self.key = orig.key
        self.value = orig.value
        self.dropout = orig.dropout
        self.num_attention_heads = orig.num_attention_heads
        self.attention_head_size = orig.attention_head_size
        self.all_head_size = orig.all_head_size
        self.position_embedding_type = orig.position_embedding_type
        self.is_decoder = getattr(orig, "is_decoder", False)
        self.layer_idx = getattr(orig, "layer_idx", None)
        self.dod_state = state

        if self.position_embedding_type != "absolute":
            raise NotImplementedError("DOD-RoBERTa only supports absolute position embeddings")
        if self.is_decoder:
            raise NotImplementedError("DOD-RoBERTa is encoder-only")

    def _project(self, linear: nn.Linear, x: Tensor, width: int, layout: str,
                 heads: int) -> Tensor:
        if width == self.attention_head_size and heads == self.num_attention_heads and layout != "hub":
            return linear(x)
        point = width * self.num_attention_heads
        if layout == "hub":  # pre-permuted weights: contiguous prefix
            return F.linear(x, linear.weight[:point], linear.bias[:point])
        mask = self.state_mask(linear)
        return F.linear(x, linear.weight[mask], linear.bias[mask])

    def state_mask(self, linear: nn.Linear) -> Tensor:
        return self.dod_state.attn_row_mask(linear.weight.device)

    @staticmethod
    def _to_sdpa_mask(attention_mask: Optional[Tensor]) -> Optional[Tensor]:
        if attention_mask is None:
            return None
        if attention_mask.dtype == torch.bool:
            return attention_mask
        # HF extended mask: 0 for keep, finfo.min for padding.
        return attention_mask > -1.0

    def forward(
        self,
        hidden_states: Tensor,
        attention_mask: Optional[Tensor] = None,
        head_mask: Optional[Tensor] = None,
        encoder_hidden_states: Optional[Tensor] = None,
        past_key_values=None,
        output_attentions: bool = False,
        cache_position: Optional[Tensor] = None,
        **kwargs,
    ):
        if head_mask is not None or encoder_hidden_states is not None or past_key_values is not None:
            raise NotImplementedError("DOD-RoBERTa: only plain encoder self-attention is supported")

        state = self.dod_state
        batch, seq_len, _ = hidden_states.shape
        heads = state.active_heads
        width = state.active_head_dim
        layout = state.layout

        def project(linear: nn.Linear) -> Tensor:
            t = self._project(linear, hidden_states, width, layout, heads)
            if layout == "hub":  # channels are (dim, head) ordered
                return t.view(batch, seq_len, width, heads).permute(0, 3, 1, 2)
            return t.view(batch, seq_len, heads, width).transpose(1, 2)

        q = project(self.query)
        k = project(self.key)
        v = project(self.value)

        # DOD keeps the original head_dim scale even for sliced widths.
        scale = self.attention_head_size ** -0.5

        if state.attn_impl == "sdpa" and not output_attentions:
            context = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=self._to_sdpa_mask(attention_mask),
                dropout_p=self.dropout.p if self.training else 0.0,
                is_causal=False,
                scale=scale,
            )
            probs = None
        else:
            scores = torch.matmul(q, k.transpose(-1, -2)) * scale
            if attention_mask is not None:
                scores = scores + attention_mask
            probs = F.softmax(scores, dim=-1)
            probs = self.dropout(probs)
            context = torch.matmul(probs, v)

        if layout == "hub":  # (B,H,S,w) -> (B,S,w,H) for the permuted output projection
            context = context.permute(0, 2, 3, 1).reshape(batch, seq_len, width * heads)
        else:
            context = context.transpose(1, 2).reshape(batch, seq_len, heads * width)
        if output_attentions:
            return context, probs
        return (context,)
