"""Qwen3 forward pass in NumPy with a KV cache.

Per layer (pre-norm residual block):

    h      = RMSNorm(x) * w_in
    q      = h @ Wq            -> [T, Hq,  hd]   then per-head RMSNorm (q_norm) then RoPE
    k      = h @ Wk            -> [T, Hkv, hd]   then per-head RMSNorm (k_norm) then RoPE
    v      = h @ Wv            -> [T, Hkv, hd]
    attn   = softmax(q k^T / sqrt(hd) + causal) v     (each KV head serves Hq/Hkv query heads)
    x      = x + attn @ Wo
    h      = RMSNorm(x) * w_post
    x      = x + (silu(h @ Wgate) * (h @ Wup)) @ Wdown
logits = RMSNorm(x) * w_final @ E^T                 (E = tied token embedding)

RoPE uses the "rotate half" convention of the reference implementation:
out = x * cos + rotate_half(x) * sin, with the frequency table duplicated
across both halves of the head dimension.

Everything is float32. Linear weights are stored transposed ([in, out]) and
contiguous so each projection is a single BLAS GEMM/GEMV; gate and up are
fused into one [D, 2F] matrix.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import Qwen3Config


def rms_norm(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    """RMSNorm over the last axis, accumulated in float32."""
    var = np.mean(np.square(x, dtype=np.float32), axis=-1, keepdims=True)
    return (x / np.sqrt(var + eps)).astype(np.float32) * w


def silu(x: np.ndarray) -> np.ndarray:
    """x * sigmoid(x), using sigmoid(x) = (1 + tanh(x/2)) / 2 so large |x| cannot overflow exp()."""
    return x * (0.5 * (1.0 + np.tanh(0.5 * x)))


def rope_tables(positions: np.ndarray, head_dim: int, theta: float) -> tuple[np.ndarray, np.ndarray]:
    """cos/sin tables [T, head_dim] for absolute positions (rotate-half layout)."""
    inv_freq = 1.0 / (theta ** (np.arange(0, head_dim, 2, dtype=np.float64) / head_dim))
    freqs = np.outer(positions.astype(np.float64), inv_freq)  # [T, hd/2]
    emb = np.concatenate([freqs, freqs], axis=-1)
    return np.cos(emb).astype(np.float32), np.sin(emb).astype(np.float32)


def apply_rope(x: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """x: [H, T, hd]; cos/sin: [T, hd]."""
    half = x.shape[-1] // 2
    rotated = np.concatenate([-x[..., half:], x[..., :half]], axis=-1)
    return x * cos + rotated * sin


@dataclass
class Layer:
    in_norm: np.ndarray
    post_norm: np.ndarray
    wq: np.ndarray  # [D, Hq*hd]
    wk: np.ndarray  # [D, Hkv*hd]
    wv: np.ndarray  # [D, Hkv*hd]
    wo: np.ndarray  # [Hq*hd, D]
    q_norm: np.ndarray  # [hd]
    k_norm: np.ndarray  # [hd]
    w_gate_up: np.ndarray  # [D, 2F]
    w_down: np.ndarray  # [F, D]


@dataclass
class KVCache:
    """Preallocated per-layer key/value buffers [Hkv, capacity, hd]; `length` positions are valid."""

    k: list[np.ndarray]
    v: list[np.ndarray]
    capacity: int
    length: int = 0

    @classmethod
    def create(cls, cfg: Qwen3Config, capacity: int) -> "KVCache":
        shape = (cfg.num_key_value_heads, capacity, cfg.head_dim)
        return cls([np.zeros(shape, np.float32) for _ in range(cfg.num_hidden_layers)],
                   [np.zeros(shape, np.float32) for _ in range(cfg.num_hidden_layers)], capacity)

    def reset(self) -> None:
        self.length = 0

    def nbytes(self) -> int:
        return sum(a.nbytes for a in self.k) + sum(a.nbytes for a in self.v)


@dataclass
class Qwen3Model:
    cfg: Qwen3Config
    embed: np.ndarray  # [V, D]
    layers: list[Layer]
    final_norm: np.ndarray
    lm_head: np.ndarray  # [V, D] (the embedding when tied)
    timings: dict = field(default_factory=dict)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_state_dict(cls, cfg: Qwen3Config, sd: dict[str, np.ndarray]) -> "Qwen3Model":
        """Build from Hugging Face tensor names (`model.layers.{i}.self_attn.q_proj.weight`, ...)."""
        sd = {k.removeprefix("model."): v for k, v in sd.items()}
        expected = expected_tensors(cfg)
        missing = sorted(set(expected) - set(sd))
        unexpected = sorted(set(sd) - set(expected) - {"lm_head.weight"})
        bad = {n: (tuple(sd[n].shape), s) for n, s in expected.items() if n in sd and tuple(sd[n].shape) != s}
        if missing or unexpected or bad:
            raise ValueError(f"checkpoint mismatch: missing={missing[:5]} unexpected={unexpected[:5]} bad_shapes={bad}")

        def lin(name: str) -> np.ndarray:  # HF Linear weight is [out, in]; store [in, out]
            return np.ascontiguousarray(sd[name].T, dtype=np.float32)

        layers = []
        for i in range(cfg.num_hidden_layers):
            p = f"layers.{i}."
            layers.append(Layer(
                in_norm=sd[p + "input_layernorm.weight"].astype(np.float32),
                post_norm=sd[p + "post_attention_layernorm.weight"].astype(np.float32),
                wq=lin(p + "self_attn.q_proj.weight"),
                wk=lin(p + "self_attn.k_proj.weight"),
                wv=lin(p + "self_attn.v_proj.weight"),
                wo=lin(p + "self_attn.o_proj.weight"),
                q_norm=sd[p + "self_attn.q_norm.weight"].astype(np.float32),
                k_norm=sd[p + "self_attn.k_norm.weight"].astype(np.float32),
                w_gate_up=np.ascontiguousarray(np.concatenate([sd[p + "mlp.gate_proj.weight"], sd[p + "mlp.up_proj.weight"]], axis=0).T, dtype=np.float32),
                w_down=lin(p + "mlp.down_proj.weight"),
            ))
        embed = np.ascontiguousarray(sd["embed_tokens.weight"], dtype=np.float32)
        lm_head = embed if cfg.tie_word_embeddings or "lm_head.weight" not in sd else np.ascontiguousarray(sd["lm_head.weight"], dtype=np.float32)
        return cls(cfg, embed, layers, sd["norm.weight"].astype(np.float32), lm_head)

    def new_cache(self, capacity: int = 2048) -> KVCache:
        return KVCache.create(self.cfg, min(capacity, self.cfg.max_position_embeddings))

    # ------------------------------------------------------------------ forward
    def _attention(self, L: Layer, h: np.ndarray, li: int, cache: KVCache | None, pos0: int, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
        c = self.cfg
        T = h.shape[0]
        hd, Hq, Hkv, G = c.head_dim, c.num_attention_heads, c.num_key_value_heads, c.group_size
        q = (h @ L.wq).reshape(T, Hq, hd).transpose(1, 0, 2)  # [Hq, T, hd]
        k = (h @ L.wk).reshape(T, Hkv, hd).transpose(1, 0, 2)  # [Hkv, T, hd]
        v = (h @ L.wv).reshape(T, Hkv, hd).transpose(1, 0, 2)
        q = apply_rope(rms_norm(q, L.q_norm, c.rms_norm_eps), cos, sin)
        k = apply_rope(rms_norm(k, L.k_norm, c.rms_norm_eps), cos, sin)
        if cache is not None:
            cache.k[li][:, pos0 : pos0 + T] = k
            cache.v[li][:, pos0 : pos0 + T] = v
            k = cache.k[li][:, : pos0 + T]
            v = cache.v[li][:, : pos0 + T]
        S = k.shape[1]
        qg = q.reshape(Hkv, G, T, hd)  # query heads grouped by the KV head they share
        scores = (qg @ k[:, None].transpose(0, 1, 3, 2)) * np.float32(1.0 / np.sqrt(hd))  # [Hkv, G, T, S]
        if T > 1:  # causal mask: query at absolute pos0+t sees keys 0..pos0+t
            mask = np.arange(S)[None, :] > (pos0 + np.arange(T))[:, None]
            scores = np.where(mask, np.float32(-np.inf), scores)
        scores -= scores.max(axis=-1, keepdims=True)
        p = np.exp(scores)
        p /= p.sum(axis=-1, keepdims=True)
        out = (p @ v[:, None]).reshape(Hq, T, hd).transpose(1, 0, 2).reshape(T, Hq * hd)
        return out @ L.wo

    def forward(self, tokens, cache: KVCache | None = None, all_logits: bool = False) -> np.ndarray:
        """Run `tokens` (appended after cache.length if a cache is given).

        Returns logits [V] for the last position, or [T, V] with all_logits.
        """
        c = self.cfg
        tokens = np.asarray(tokens, dtype=np.int64)
        T = len(tokens)
        if T == 0:
            raise ValueError("empty token sequence")
        if tokens.min() < 0 or tokens.max() >= c.vocab_size:
            raise ValueError("token id out of range")
        pos0 = cache.length if cache is not None else 0
        if cache is not None and pos0 + T > cache.capacity:
            raise ValueError(f"KV cache capacity {cache.capacity} exceeded ({pos0 + T} tokens)")
        cos, sin = rope_tables(np.arange(pos0, pos0 + T), c.head_dim, c.rope_theta)
        x = self.embed[tokens]
        for li, L in enumerate(self.layers):
            x = x + self._attention(L, rms_norm(x, L.in_norm, c.rms_norm_eps), li, cache, pos0, cos, sin)
            h = rms_norm(x, L.post_norm, c.rms_norm_eps)
            gu = h @ L.w_gate_up
            F = gu.shape[-1] // 2
            x = x + (silu(gu[:, :F]) * gu[:, F:]) @ L.w_down
        if cache is not None:
            cache.length = pos0 + T
        h = rms_norm(x if all_logits else x[-1:], self.final_norm, c.rms_norm_eps)
        logits = h @ self.lm_head.T
        return logits if all_logits else logits[0]


def expected_tensors(cfg: Qwen3Config) -> dict[str, tuple[int, ...]]:
    """Tensor names (without the `model.` prefix) and shapes of a Qwen3 checkpoint."""
    D, F, hd = cfg.hidden_size, cfg.intermediate_size, cfg.head_dim
    q, kv = cfg.num_attention_heads * hd, cfg.num_key_value_heads * hd
    out: dict[str, tuple[int, ...]] = {"embed_tokens.weight": (cfg.vocab_size, D), "norm.weight": (D,)}
    for i in range(cfg.num_hidden_layers):
        p = f"layers.{i}."
        out.update({
            p + "input_layernorm.weight": (D,), p + "post_attention_layernorm.weight": (D,),
            p + "self_attn.q_proj.weight": (q, D), p + "self_attn.k_proj.weight": (kv, D),
            p + "self_attn.v_proj.weight": (kv, D), p + "self_attn.o_proj.weight": (D, q),
            p + "self_attn.q_norm.weight": (hd,), p + "self_attn.k_norm.weight": (hd,),
            p + "mlp.gate_proj.weight": (F, D), p + "mlp.up_proj.weight": (F, D), p + "mlp.down_proj.weight": (D, F),
        })
    return out


def load(path: str) -> Qwen3Model:
    """Load a Hugging Face Qwen3 directory (config.json + model.safetensors)."""
    from pathlib import Path

    from .weights import load_safetensors

    p = Path(path)
    cfg = Qwen3Config.from_hf(p)
    files = sorted(p.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no .safetensors files in {p}")
    sd: dict[str, np.ndarray] = {}
    for f in files:
        sd.update(load_safetensors(f))
    return Qwen3Model.from_state_dict(cfg, sd)
