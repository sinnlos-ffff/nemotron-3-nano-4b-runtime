"""Model configuration and architecture dimensions."""

import json
from dataclasses import dataclass
from pathlib import Path


MODEL_ID = "nvidia/NVIDIA-Nemotron-3-Nano-4B-BF16"
MODEL_REVISION = "dfaf35de3e30f1867dd8dbc38a7fc9fb52d3914f"


@dataclass(frozen=True)
class MambaConfig:
    hidden_size: int
    mamba_num_heads: int
    mamba_head_dim: int
    n_groups: int
    ssm_state_size: int
    conv_kernel: int = 4
    layer_norm_epsilon: float = 1e-5
    use_bias: bool = False
    use_conv_bias: bool = True

    @classmethod
    def from_json(cls, path: str | Path) -> "MambaConfig":
        values = json.loads(Path(path).read_text())
        return cls(**{name: values[name] for name in cls.__dataclass_fields__ if name in values})

    @classmethod
    def tiny(cls) -> "MambaConfig":
        return cls(hidden_size=16, mamba_num_heads=4, mamba_head_dim=8,
                   n_groups=2, ssm_state_size=3)

    @property
    def inner_size(self) -> int:
        return self.mamba_num_heads * self.mamba_head_dim

    @property
    def conv_dim(self) -> int:
        """Combined width of x, B, and C."""
        return self.inner_size + (2 * self.n_groups * self.ssm_state_size)

    @property
    def projection_size(self) -> int:
        """Combined width of gate, x, B, C, and dt."""
        return self.inner_size + self.conv_dim + self.mamba_num_heads


@dataclass(frozen=True)
class NemotronConfig(MambaConfig):
    vocab_size: int = 131072
    hybrid_override_pattern: str = "M-M-M-MM-M-M*-M-M*-M-M-M*-M-M-MM*-MMM-M-M-"
    num_hidden_layers: int = 42
    intermediate_size: int = 12544
    num_attention_heads: int = 40
    num_key_value_heads: int = 8
    attention_head_dim: int = 128
    attention_bias: bool = False
    mlp_bias: bool = False
    residual_in_fp32: bool = False
    tie_word_embeddings: bool = False
    max_position_embeddings: int = 262144
    eos_token_id: int | list[int] = 2

    def __post_init__(self):
        dimensions = (self.hidden_size, self.mamba_num_heads, self.mamba_head_dim,
                      self.n_groups, self.ssm_state_size, self.conv_kernel,
                      self.vocab_size, self.intermediate_size, self.num_attention_heads,
                      self.num_key_value_heads, self.attention_head_dim,
                      self.max_position_embeddings)
        if any(value <= 0 for value in dimensions):
            raise ValueError("Model dimensions must be positive")
        if self.mamba_num_heads % self.n_groups:
            raise ValueError("Mamba heads must be divisible by groups")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("Attention heads must be divisible by KV heads")
        if len(self.hybrid_override_pattern) != self.num_hidden_layers or not self.num_hidden_layers:
            raise ValueError("Layer pattern length must match num_hidden_layers")
        if set(self.hybrid_override_pattern) - set("M*-"):
            raise ValueError("Layer pattern supports only M (Mamba), * (attention), - (MLP)")

    @classmethod
    def from_dict(cls, values: dict) -> "NemotronConfig":
        for name, expected in (("model_type", "nemotron_h"), ("mlp_hidden_act", "relu2"),
                               ("mamba_hidden_act", "silu")):
            if values.get(name, expected) != expected:
                raise ValueError(f"Unsupported {name}: {values[name]}")
        if values.get("sliding_window") is not None:
            raise ValueError("Sliding-window attention is not supported")
        if tuple(values.get("mamba_dt_limit", (0., float("inf")))) != (0., float("inf")):
            raise ValueError("Nondefault Mamba time-step limits are not supported")
        fields = {name: values[name] for name in cls.__dataclass_fields__ if name in values}
        fields["attention_head_dim"] = values.get("attention_head_dim", values.get("head_dim", 128))
        return cls(**fields)

    @classmethod
    def from_json(cls, path: str | Path) -> "NemotronConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    @classmethod
    def tiny(cls) -> "NemotronConfig":
        return cls(hidden_size=16, mamba_num_heads=4, mamba_head_dim=8,
                   n_groups=2, ssm_state_size=3, vocab_size=32,
                   hybrid_override_pattern="M*-M", num_hidden_layers=4,
                   intermediate_size=24, num_attention_heads=4,
                   num_key_value_heads=2, attention_head_dim=6,
                   max_position_embeddings=128)
