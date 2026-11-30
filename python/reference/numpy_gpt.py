"""Independent NumPy reference implementation of the GPT-2 style forward pass.

This is the correctness oracle for both the TypeScript CPU implementation and
the WebGPU kernels.  Everything is computed in float64 internally unless the
caller passes float32 arrays and ``dtype=np.float32``.

Weight naming / layout follows GPT-2 (``Conv1D``): linear weights are stored
``[in_features, out_features]`` so ``y = x @ W + b``.

Tensor shapes (T = sequence length, D = d_model, H = n_heads, hd = D/H):
    wte  [V, D]       token embedding (also the tied LM head)
    wpe  [Tmax, D]    learned positional embedding
    h.{i}.ln_1.weight/bias           [D]
    h.{i}.attn.c_attn.weight/bias    [D, 3D] / [3D]   (q | k | v)
    h.{i}.attn.c_proj.weight/bias    [D, D]  / [D]
    h.{i}.ln_2.weight/bias           [D]
    h.{i}.mlp.c_fc.weight/bias       [D, F]  / [F]
    h.{i}.mlp.c_proj.weight/bias     [F, D]  / [D]
    ln_f.weight/bias                 [D]
"""
from __future__ import annotations

import math

import numpy as np

from .config import GPTConfig


# ----------------------------------------------------------------- primitives
def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Explicit-loop-free matrix product, kept as a named op for tests."""
    if a.shape[-1] != b.shape[0]:
        raise ValueError(f"matmul shape mismatch {a.shape} @ {b.shape}")
    return a @ b


def linear(x: np.ndarray, w: np.ndarray, b: np.ndarray | None) -> np.ndarray:
    y = matmul(x, w)
    return y + b if b is not None else y


def layer_norm(x: np.ndarray, gamma: np.ndarray, beta: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)  # biased variance (PyTorch semantics)
    return (x - mean) / np.sqrt(var + eps) * gamma + beta


def gelu(x: np.ndarray) -> np.ndarray:
    """tanh-approximated GELU, as used by GPT-2 ("gelu_new")."""
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / e.sum(axis=axis, keepdims=True)


def causal_mask(t_q: int, t_k: int, pos0: int) -> np.ndarray:
    """Boolean mask [t_q, t_k]: True where query (absolute pos0+i) may attend key j."""
    q_pos = pos0 + np.arange(t_q)[:, None]
    k_pos = np.arange(t_k)[None, :]
    return k_pos <= q_pos


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray, pos0: int) -> np.ndarray:
    """Causal multi-head attention.

    q: [H, Tq, hd], k/v: [H, Tk, hd] (Tk = pos0 + Tq when using a KV cache).
    Returns [H, Tq, hd].
    """
    hd = q.shape[-1]
    scores = q @ k.transpose(0, 2, 1) / math.sqrt(hd)  # [H, Tq, Tk]
    mask = causal_mask(q.shape[1], k.shape[1], pos0)
    scores = np.where(mask[None], scores, -np.inf)
    return softmax(scores, axis=-1) @ v


# ------------------------------------------------------------------- KV cache
class KVCache:
    def __init__(self, cfg: GPTConfig, dtype=np.float64):
        shape = (cfg.n_layers, cfg.n_heads, cfg.context_length, cfg.head_dim)
        self.k = np.zeros(shape, dtype=dtype)
        self.v = np.zeros(shape, dtype=dtype)
        self.length = 0


# -------------------------------------------------------------------- forward
def forward(
    tokens: list[int] | np.ndarray,
    weights: dict[str, np.ndarray],
    cfg: GPTConfig,
    cache: KVCache | None = None,
    dtype=np.float64,
) -> np.ndarray:
    """Run the transformer on ``tokens`` and return logits [T, V].

    With ``cache`` the tokens are appended at position ``cache.length``
    (incremental decoding); without it they start at position 0.
    """
    tokens = np.asarray(tokens, dtype=np.int64)
    t = tokens.shape[0]
    pos0 = cache.length if cache is not None else 0
    if t == 0:
        raise ValueError("empty token sequence")
    if pos0 + t > cfg.context_length:
        raise ValueError(f"sequence length {pos0 + t} exceeds context length {cfg.context_length}")
    if tokens.min() < 0 or tokens.max() >= cfg.vocab_size:
        raise ValueError("token id out of range")

    W = {k: v.astype(dtype) for k, v in weights.items()}
    D, H, hd = cfg.d_model, cfg.n_heads, cfg.head_dim
    x = W["wte"][tokens] + W["wpe"][pos0 : pos0 + t]
    for li in range(cfg.n_layers):
        p = f"h.{li}."
        h = layer_norm(x, W[p + "ln_1.weight"], W[p + "ln_1.bias"], cfg.layer_norm_eps)
        qkv = linear(h, W[p + "attn.c_attn.weight"], W[p + "attn.c_attn.bias"])  # [t, 3D]
        q, k, v = (qkv[:, i * D : (i + 1) * D].reshape(t, H, hd).transpose(1, 0, 2) for i in range(3))
        if cache is not None:
            cache.k[li, :, pos0 : pos0 + t] = k
            cache.v[li, :, pos0 : pos0 + t] = v
            k_all, v_all = cache.k[li, :, : pos0 + t], cache.v[li, :, : pos0 + t]
        else:
            k_all, v_all = k, v
        a = attention(q, k_all, v_all, pos0).transpose(1, 0, 2).reshape(t, D)
        x = x + linear(a, W[p + "attn.c_proj.weight"], W[p + "attn.c_proj.bias"])
        h = layer_norm(x, W[p + "ln_2.weight"], W[p + "ln_2.bias"], cfg.layer_norm_eps)
        h = gelu(linear(h, W[p + "mlp.c_fc.weight"], W[p + "mlp.c_fc.bias"]))
        x = x + linear(h, W[p + "mlp.c_proj.weight"], W[p + "mlp.c_proj.bias"])
    x = layer_norm(x, W["ln_f.weight"], W["ln_f.bias"], cfg.layer_norm_eps)
    lm_head = W["wte"] if cfg.tied_embeddings else W["lm_head.weight"]
    logits = x @ lm_head.T
    if cache is not None:
        cache.length = pos0 + t
    return logits


def tensor_shapes(cfg: GPTConfig) -> dict[str, tuple[int, ...]]:
    """Canonical tensor names and shapes for a configuration, in file order."""
    D, F = cfg.d_model, cfg.d_ff
    shapes: dict[str, tuple[int, ...]] = {"wte": (cfg.vocab_size, D), "wpe": (cfg.context_length, D)}
    for i in range(cfg.n_layers):
        p = f"h.{i}."
        shapes.update({
            p + "ln_1.weight": (D,), p + "ln_1.bias": (D,),
            p + "attn.c_attn.weight": (D, 3 * D), p + "attn.c_attn.bias": (3 * D,),
            p + "attn.c_proj.weight": (D, D), p + "attn.c_proj.bias": (D,),
            p + "ln_2.weight": (D,), p + "ln_2.bias": (D,),
            p + "mlp.c_fc.weight": (D, F), p + "mlp.c_fc.bias": (F,),
            p + "mlp.c_proj.weight": (F, D), p + "mlp.c_proj.bias": (D,),
        })
    shapes["ln_f.weight"] = (D,)
    shapes["ln_f.bias"] = (D,)
    if not cfg.tied_embeddings:
        shapes["lm_head.weight"] = (cfg.vocab_size, D)
    return shapes


def random_weights(cfg: GPTConfig, seed: int = 0, std: float = 0.02) -> dict[str, np.ndarray]:
    """Deterministic random weights (GPT-2 style init) for tests. Never shipped as a model."""
    rng = np.random.default_rng(seed)
    out = {}
    for name, shape in tensor_shapes(cfg).items():
        if name.endswith("ln_1.weight") or name.endswith("ln_2.weight") or name == "ln_f.weight":
            out[name] = (1.0 + 0.1 * rng.standard_normal(shape)).astype(np.float32)
        elif name.endswith(".bias"):
            out[name] = (0.02 * rng.standard_normal(shape)).astype(np.float32)
        else:
            out[name] = (std * rng.standard_normal(shape)).astype(np.float32)
    return out
