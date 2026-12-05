"""Elastic width primitives for RoBERTa.

All modules keep the *maximum* weights (HF shapes/names) and slice prefixes at
forward time according to a shared ``ElasticState``.  Unlike the DOD
implementation, the attention scale is recomputed from the active head dim
(``hd ** -0.5``), matching ``DOD/deit/elastic/ops.py``.
"""

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from .configs import SubnetConfig, full_config, width_of


class ElasticState:
    def __init__(self, hidden_size, num_heads, intermediate_size, num_layers):
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.head_dim_full = self.hidden_size // self.num_heads
        self.intermediate_size = int(intermediate_size)
        self.num_layers = int(num_layers)
        self.cfg = full_config()

    def set(self, cfg: SubnetConfig):
        self.cfg = cfg

    def _layer_mult(self, layer_idx, global_mult):
        lm = self.cfg.layer_mults
        if lm is not None and layer_idx is not None:
            return lm[layer_idx]
        return global_mult

    def hidden_width(self) -> int:
        return width_of(self.hidden_size, self.cfg.embed_mult, self.cfg.round_mode)

    def head_dim(self, layer_idx: Optional[int]) -> int:
        mult = self._layer_mult(layer_idx, self.cfg.head_mult)
        return width_of(self.head_dim_full, mult, self.cfg.round_mode)

    def ffn_width(self, layer_idx: Optional[int]) -> int:
        mult = self._layer_mult(layer_idx, self.cfg.mlp_mult)
        return width_of(self.intermediate_size, mult, self.cfg.round_mode)


class ElasticEmbedding(nn.Embedding):
    """Embedding whose output channels are sliced to the residual width."""

    def __init__(self, src: nn.Embedding, state: ElasticState):
        super().__init__(src.num_embeddings, src.embedding_dim, padding_idx=src.padding_idx,
                         max_norm=src.max_norm, norm_type=src.norm_type,
                         scale_grad_by_freq=src.scale_grad_by_freq, sparse=src.sparse)
        self.weight = src.weight
        self.state = state

    def forward(self, input: Tensor) -> Tensor:
        c = self.state.hidden_width()
        w = self.weight if c == self.embedding_dim else self.weight[:, :c]
        return F.embedding(input, w, self.padding_idx, self.max_norm, self.norm_type,
                           self.scale_grad_by_freq, self.sparse)


class ElasticLayerNorm(nn.Module):
    """LayerNorm over the active channel prefix."""

    def __init__(self, src: nn.LayerNorm, state: ElasticState):
        super().__init__()
        self.weight = src.weight
        self.bias = src.bias
        self.eps = src.eps
        self.state = state

    def forward(self, x: Tensor) -> Tensor:
        c = x.shape[-1]
        return F.layer_norm(x, (c,), self.weight[:c], self.bias[:c], self.eps)


class ElasticLinear(nn.Linear):
    ROLES = ("attn_qkv", "attn_out", "ffn_in", "ffn_out", "head_in")

    def __init__(self, src: nn.Linear, state: ElasticState, role: str, layer_idx: Optional[int] = None):
        if role not in self.ROLES:
            raise ValueError(f"unknown role {role}")
        super().__init__(src.in_features, src.out_features, bias=src.bias is not None)
        self.weight = src.weight
        self.bias = src.bias
        self.state = state
        self.role = role
        self.layer_idx = layer_idx

    def extra_repr(self) -> str:
        return f"{super().extra_repr()}, role={self.role}, layer={self.layer_idx}"

    def forward(self, x: Tensor) -> Tensor:
        st = self.state
        c = st.hidden_width()
        H, hd0 = st.num_heads, st.head_dim_full

        if self.role == "head_in":
            if c == self.in_features:
                return F.linear(x, self.weight, self.bias)
            return F.linear(x, self.weight[:, :c], self.bias)

        if self.role == "attn_qkv":
            hd = st.head_dim(self.layer_idx)
            if c == self.in_features and hd == hd0:
                return F.linear(x, self.weight, self.bias)
            w = self.weight.view(H, hd0, self.in_features)[:, :hd, :c].reshape(H * hd, c)
            b = self.bias.view(H, hd0)[:, :hd].reshape(-1)
            return F.linear(x, w, b)

        if self.role == "attn_out":
            hd = st.head_dim(self.layer_idx)
            if c == self.out_features and hd == hd0:
                return F.linear(x, self.weight, self.bias)
            w = self.weight.view(self.out_features, H, hd0)[:c, :, :hd].reshape(c, H * hd)
            return F.linear(x, w, self.bias[:c])

        h = st.ffn_width(self.layer_idx)
        if self.role == "ffn_in":
            if c == self.in_features and h == self.out_features:
                return F.linear(x, self.weight, self.bias)
            return F.linear(x, self.weight[:h, :c], self.bias[:h])

        # ffn_out
        if c == self.out_features and h == self.in_features:
            return F.linear(x, self.weight, self.bias)
        return F.linear(x, self.weight[:c, :h], self.bias[:c])


class ElasticSelfAttention(nn.Module):
    def __init__(self, orig: nn.Module, state: ElasticState, layer_idx: int):
        super().__init__()
        self.query = ElasticLinear(orig.query, state, "attn_qkv", layer_idx)
        self.key = ElasticLinear(orig.key, state, "attn_qkv", layer_idx)
        self.value = ElasticLinear(orig.value, state, "attn_qkv", layer_idx)
        self.dropout = orig.dropout
        self.num_attention_heads = orig.num_attention_heads
        self.attention_head_size = orig.attention_head_size
        self.all_head_size = orig.all_head_size
        self.position_embedding_type = orig.position_embedding_type
        self.is_decoder = getattr(orig, "is_decoder", False)
        self.layer_idx = layer_idx
        self.state = state

        if self.position_embedding_type != "absolute":
            raise NotImplementedError("only absolute position embeddings are supported")
        if self.is_decoder:
            raise NotImplementedError("encoder-only")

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
            raise NotImplementedError("plain encoder self-attention only")

        batch, seq_len, _ = hidden_states.shape
        heads = self.num_attention_heads
        hd = self.state.head_dim(self.layer_idx)

        def shape(t: Tensor) -> Tensor:
            return t.view(batch, seq_len, heads, hd).transpose(1, 2)

        q = shape(self.query(hidden_states))
        k = shape(self.key(hidden_states))
        v = shape(self.value(hidden_states))

        scale = hd ** -0.5  # recomputed from the active head dim (elastic methods)
        scores = torch.matmul(q, k.transpose(-1, -2)) * scale
        if attention_mask is not None:
            scores = scores + attention_mask
        probs = F.softmax(scores, dim=-1)
        probs = self.dropout(probs)
        context = torch.matmul(probs, v)
        context = context.transpose(1, 2).reshape(batch, seq_len, heads * hd)

        if output_attentions:
            return context, probs
        return (context,)
