"""Model configuration shared by the NumPy reference, training and conversion code.

The same fields (camelCase) appear in ``model.json`` and in
``src/core/config/modelConfig.ts``.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int = 8192
    d_model: int = 256
    n_layers: int = 4
    n_heads: int = 4
    context_length: int = 256
    d_ff: int = 1024
    layer_norm_eps: float = 1e-5
    tied_embeddings: bool = True

    def __post_init__(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    def parameter_count(self) -> int:
        d, f, v, t = self.d_model, self.d_ff, self.vocab_size, self.context_length
        per_layer = (
            2 * d  # ln_1
            + d * 3 * d + 3 * d  # c_attn
            + d * d + d  # attn c_proj
            + 2 * d  # ln_2
            + d * f + f  # c_fc
            + f * d + d  # mlp c_proj
        )
        total = v * d + t * d + self.n_layers * per_layer + 2 * d
        if not self.tied_embeddings:
            total += v * d
        return total

    def to_json(self) -> dict:
        return {
            "vocabSize": self.vocab_size,
            "dModel": self.d_model,
            "nLayers": self.n_layers,
            "nHeads": self.n_heads,
            "contextLength": self.context_length,
            "dFF": self.d_ff,
            "layerNormEps": self.layer_norm_eps,
            "tiedEmbeddings": self.tied_embeddings,
        }

    @classmethod
    def from_json(cls, obj: dict) -> "GPTConfig":
        return cls(
            vocab_size=int(obj["vocabSize"]),
            d_model=int(obj["dModel"]),
            n_layers=int(obj["nLayers"]),
            n_heads=int(obj["nHeads"]),
            context_length=int(obj["contextLength"]),
            d_ff=int(obj["dFF"]),
            layer_norm_eps=float(obj.get("layerNormEps", 1e-5)),
            tied_embeddings=bool(obj.get("tiedEmbeddings", True)),
        )

    def replace(self, **kw) -> "GPTConfig":
        d = asdict(self)
        d.update(kw)
        return GPTConfig(**d)


PRESETS: dict[str, GPTConfig] = {
    # Spec "initial" configuration. ~5.3M parameters (verified by tests).
    "tiny": GPTConfig(vocab_size=8192, d_model=256, n_layers=4, n_heads=4, context_length=256, d_ff=1024),
    # ~13.9M parameters; within the 10-15M target band.
    "small": GPTConfig(vocab_size=8192, d_model=384, n_layers=6, n_heads=6, context_length=256, d_ff=1536),
    # GPT-2 Small (124M) architecture. Compatibility target only, see docs/ROADMAP.md.
    "gpt2": GPTConfig(vocab_size=50257, d_model=768, n_layers=12, n_heads=12, context_length=1024, d_ff=3072),
}
