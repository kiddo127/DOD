"""Build an elastic-width RoBERTa supernet (HF state_dict compatible)."""

from dod.model import build_plain_model

from .configs import SubnetConfig, full_config, width_of
from .ops import (
    ElasticEmbedding,
    ElasticLayerNorm,
    ElasticLinear,
    ElasticSelfAttention,
    ElasticState,
)

__all__ = [
    "build_elastic_roberta",
    "set_config",
    "full_width",
    "active_params",
]


def build_elastic_roberta(model_name="roberta-base", num_labels=2, local_files_only=True):
    model = build_plain_model(model_name, num_labels, local_files_only=local_files_only)
    config = model.config
    state = ElasticState(
        hidden_size=config.hidden_size,
        num_heads=config.num_attention_heads,
        intermediate_size=config.intermediate_size,
        num_layers=config.num_hidden_layers,
    )

    emb = model.roberta.embeddings
    emb.word_embeddings = ElasticEmbedding(emb.word_embeddings, state)
    emb.position_embeddings = ElasticEmbedding(emb.position_embeddings, state)
    emb.token_type_embeddings = ElasticEmbedding(emb.token_type_embeddings, state)
    emb.LayerNorm = ElasticLayerNorm(emb.LayerNorm, state)

    for i, layer in enumerate(model.roberta.encoder.layer):
        layer.attention.self = ElasticSelfAttention(layer.attention.self, state, i)
        layer.attention.output.dense = ElasticLinear(layer.attention.output.dense, state, "attn_out", i)
        layer.attention.output.LayerNorm = ElasticLayerNorm(layer.attention.output.LayerNorm, state)
        layer.intermediate.dense = ElasticLinear(layer.intermediate.dense, state, "ffn_in", i)
        layer.output.dense = ElasticLinear(layer.output.dense, state, "ffn_out", i)
        layer.output.LayerNorm = ElasticLayerNorm(layer.output.LayerNorm, state)

    model.classifier.dense = ElasticLinear(model.classifier.dense, state, "head_in")

    model.elastic_state = state
    return model


def set_config(model, cfg: SubnetConfig):
    model.elastic_state.set(cfg)


def full_width(model):
    set_config(model, full_config())


def active_params(model, cfg: SubnetConfig) -> int:
    config = model.config
    c = width_of(config.hidden_size, cfg.embed_mult, cfg.round_mode)
    heads = config.num_attention_heads
    head_dim_full = config.hidden_size // heads

    total = (config.vocab_size * c
             + config.max_position_embeddings * c
             + config.type_vocab_size * c
             + 2 * c)  # embedding LayerNorm

    for i in range(config.num_hidden_layers):
        mult = cfg.layer_mults[i] if cfg.layer_mults is not None else None
        hd = width_of(head_dim_full, cfg.head_mult if mult is None else mult, cfg.round_mode)
        h = width_of(config.intermediate_size, cfg.mlp_mult if mult is None else mult, cfg.round_mode)
        total += 4 * c                                # two LayerNorms (gain+bias)
        total += 3 * (heads * hd * c + heads * hd)    # q/k/v
        total += c * heads * hd + c                   # attention output
        total += h * c + h                            # fc1
        total += c * h + c                            # fc2

    head_hidden = config.hidden_size                  # classifier dense output stays full
    total += head_hidden * c + head_hidden
    total += config.num_labels * head_hidden + config.num_labels
    return int(total)
