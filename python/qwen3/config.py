"""Qwen3 model configuration (decoder-only, pre-RMSNorm, GQA, QK-norm, SwiGLU, RoPE)."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int = 151936
    hidden_size: int = 1024
    intermediate_size: int = 3072
    num_hidden_layers: int = 28
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    head_dim: int = 128
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 40960
    tie_word_embeddings: bool = True
    bos_token_id: int = 151643
    eos_token_id: int = 151645

    def __post_init__(self) -> None:
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be a multiple of num_key_value_heads")

    @property
    def group_size(self) -> int:
        """Query heads sharing one key/value head (grouped-query attention)."""
        return self.num_attention_heads // self.num_key_value_heads

    @classmethod
    def from_hf(cls, path: str | Path) -> "Qwen3Config":
        p = Path(path)
        raw = json.loads((p / "config.json" if p.is_dir() else p).read_text())
        if raw.get("model_type") != "qwen3":
            raise ValueError(f"not a qwen3 config: model_type={raw.get('model_type')!r}")
        if raw.get("rope_scaling") not in (None, {}):
            raise NotImplementedError("rope_scaling is not supported")
        eos = raw.get("eos_token_id", 151645)
        return cls(
            vocab_size=raw["vocab_size"],
            hidden_size=raw["hidden_size"],
            intermediate_size=raw["intermediate_size"],
            num_hidden_layers=raw["num_hidden_layers"],
            num_attention_heads=raw["num_attention_heads"],
            num_key_value_heads=raw["num_key_value_heads"],
            head_dim=raw.get("head_dim") or raw["hidden_size"] // raw["num_attention_heads"],
            rms_norm_eps=raw["rms_norm_eps"],
            rope_theta=float(raw["rope_theta"]),
            max_position_embeddings=raw["max_position_embeddings"],
            tie_word_embeddings=raw.get("tie_word_embeddings", True),
            bos_token_id=raw.get("bos_token_id") or 151643,
            eos_token_id=eos[0] if isinstance(eos, list) else eos,
        )

    def parameter_count(self) -> int:
        d, f, v, hd = self.hidden_size, self.intermediate_size, self.vocab_size, self.head_dim
        q, kv = self.num_attention_heads * hd, self.num_key_value_heads * hd
        per_layer = 2 * d + d * q + 2 * d * kv + q * d + 2 * hd + 3 * d * f
        return v * d + self.num_hidden_layers * per_layer + d + (0 if self.tie_word_embeddings else v * d)
