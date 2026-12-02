"""Checkpoint-compatible hybrid Nemotron model using only PyTorch operators."""

from dataclasses import dataclass, field

import torch
from torch import Tensor, nn
from torch.nn import functional as functional

from .config import NemotronConfig
from .mamba2 import Mamba2, MambaState


@dataclass
class AttentionState:
    key: Tensor
    value: Tensor


@dataclass
class ModelCache:
    layers: list[MambaState | AttentionState | None] = field(default_factory=list)
    length: int = 0


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, values: Tensor) -> Tensor:
        normalized = values.float() * torch.rsqrt(values.float().square().mean(-1, keepdim=True) + self.eps)
        return (normalized * self.weight.float()).to(values.dtype)


class Attention(nn.Module):
    def __init__(self, config: NemotronConfig):
        super().__init__()
        self.config = config
        self.q_proj = nn.Linear(config.hidden_size, config.num_attention_heads * config.attention_head_dim,
                                bias=config.attention_bias)
        self.k_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * config.attention_head_dim,
                                bias=config.attention_bias)
        self.v_proj = nn.Linear(config.hidden_size, config.num_key_value_heads * config.attention_head_dim,
                                bias=config.attention_bias)
        self.o_proj = nn.Linear(config.num_attention_heads * config.attention_head_dim, config.hidden_size,
                                bias=config.attention_bias)

    def forward(self, hidden_states: Tensor, state: AttentionState | None = None) -> tuple[Tensor, AttentionState]:
        batch_size, seq_len, _ = hidden_states.shape
        config = self.config
        query = self.q_proj(hidden_states).reshape(
            batch_size, seq_len, config.num_attention_heads, config.attention_head_dim,
        ).transpose(1, 2)
        key = self.k_proj(hidden_states).reshape(
            batch_size, seq_len, config.num_key_value_heads, config.attention_head_dim,
        ).transpose(1, 2)
        value = self.v_proj(hidden_states).reshape(
            batch_size, seq_len, config.num_key_value_heads, config.attention_head_dim,
        ).transpose(1, 2)
        previous_length = 0 if state is None else state.key.shape[2]
        if state is not None:
            key = torch.cat((state.key, key), dim=2)
            value = torch.cat((state.value, value), dim=2)
        next_state = AttentionState(key, value)
        repeats = config.num_attention_heads // config.num_key_value_heads
        key = key.repeat_interleave(repeats, dim=1)
        value = value.repeat_interleave(repeats, dim=1)
        mask = None
        if previous_length and seq_len > 1:
            query_positions = previous_length + torch.arange(seq_len, device=query.device)
            mask = torch.arange(key.shape[2], device=query.device)[None, :] <= query_positions[:, None]
        attended = functional.scaled_dot_product_attention(
            query, key, value, attn_mask=mask,
            is_causal=previous_length == 0 and seq_len > 1,
        )
        attended = attended.transpose(1, 2).reshape(batch_size, seq_len, -1)
        return self.o_proj(attended), next_state


class MLP(nn.Module):
    def __init__(self, config: NemotronConfig):
        super().__init__()
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=config.mlp_bias)

    def forward(self, values: Tensor) -> Tensor:
        return self.down_proj(functional.relu(self.up_proj(values)).square())


class Block(nn.Module):
    def __init__(self, config: NemotronConfig, kind: str):
        super().__init__()
        self.norm = RMSNorm(config.hidden_size, config.layer_norm_epsilon)
        self.kind = kind
        self.residual_in_fp32 = config.residual_in_fp32
        self.mixer = {"M": Mamba2, "*": Attention, "-": MLP}[kind](config)

    def forward(self, values: Tensor, state=None, use_cache: bool = False):
        normalized = self.norm(values.to(self.norm.weight.dtype))
        residual = values.float() if self.residual_in_fp32 else values
        next_state = None
        if self.kind == "M":
            if use_cache:
                mixed, next_state = self.mixer.forward_cached(normalized, state)
            else:
                mixed = self.mixer(normalized)
        elif self.kind == "*":
            mixed, next_state = self.mixer(normalized, state)
        else:
            mixed = self.mixer(normalized)
        return residual + mixed, next_state


class Backbone(nn.Module):
    def __init__(self, config: NemotronConfig):
        super().__init__()
        self.embeddings = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Block(config, kind) for kind in config.hybrid_override_pattern)
        self.norm_f = RMSNorm(config.hidden_size, config.layer_norm_epsilon)


class NemotronForCausalLM(nn.Module):
    def __init__(self, config: NemotronConfig | dict):
        super().__init__()
        self.config = NemotronConfig.from_dict(config) if isinstance(config, dict) else config
        self.backbone = Backbone(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        if self.config.tie_word_embeddings:
            self.lm_head.weight = self.backbone.embeddings.weight

    def forward(
        self, input_ids: Tensor, cache: ModelCache | None = None,
        use_cache: bool = False, logits_to_keep: int = 0,
    ) -> Tensor | tuple[Tensor, ModelCache]:
        if input_ids.ndim != 2 or input_ids.shape[1] == 0:
            raise ValueError("input_ids must have shape [batch, nonempty length]")
        if cache is not None and not use_cache:
            raise ValueError("A cache requires use_cache=True")
        if logits_to_keep < 0:
            raise ValueError("logits_to_keep must be nonnegative")
        previous_length = 0 if cache is None else cache.length
        if previous_length + input_ids.shape[1] > self.config.max_position_embeddings:
            raise ValueError("Input exceeds the configured context length")
        if cache is not None and len(cache.layers) != len(self.backbone.layers):
            raise ValueError("Cache layer count does not match model")
        values = self.backbone.embeddings(input_ids)
        next_layers = []
        for index, layer in enumerate(self.backbone.layers):
            state = None if cache is None else cache.layers[index]
            values, next_state = layer(values, state, use_cache)
            next_layers.append(next_state)
        values = self.backbone.norm_f(values)
        if logits_to_keep:
            values = values[:, -logits_to_keep:]
        logits = self.lm_head(values.to(self.lm_head.weight.dtype)).float()
        if use_cache:
            return logits, ModelCache(next_layers, previous_length + input_ids.shape[1])
        return logits
