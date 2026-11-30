import math

import numpy as np
import pytest

from reference import numpy_gpt as ref
from reference.config import PRESETS, GPTConfig

MICRO = GPTConfig(vocab_size=97, d_model=48, n_layers=2, n_heads=3, context_length=32, d_ff=80)


def test_parameter_counts():
    assert PRESETS["tiny"].parameter_count() == 5_322_240
    assert 10_000_000 <= PRESETS["small"].parameter_count() <= 15_000_000
    assert PRESETS["gpt2"].parameter_count() == 124_439_808  # published GPT-2 small count
    w = ref.random_weights(MICRO)
    assert sum(a.size for a in w.values()) == MICRO.parameter_count()


def test_matmul_against_loops():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((4, 6)), rng.standard_normal((6, 5))
    loops = np.array([[sum(a[i, k] * b[k, j] for k in range(6)) for j in range(5)] for i in range(4)])
    assert np.allclose(ref.matmul(a, b), loops)
    with pytest.raises(ValueError):
        ref.matmul(a, a)


def test_layer_norm_statistics():
    x = np.random.default_rng(1).standard_normal((3, 64)) * 5 + 2
    y = ref.layer_norm(x, np.ones(64), np.zeros(64), 1e-5)
    assert np.allclose(y.mean(-1), 0, atol=1e-9)
    assert np.allclose(y.var(-1), 1, atol=1e-3)


def test_gelu_known_values():
    assert ref.gelu(np.array([0.0]))[0] == 0
    assert abs(ref.gelu(np.array([1.0]))[0] - 0.8411919906) < 1e-8
    assert abs(ref.gelu(np.array([-3.0]))[0] - (-0.0036373920817)) < 1e-9


def test_softmax_stable_and_normalised():
    x = np.array([[1000.0, 1001.0, 1002.0], [-1e4, 0.0, 1e4]])
    s = ref.softmax(x)
    assert np.all(np.isfinite(s)) and np.allclose(s.sum(-1), 1)


def test_causal_mask():
    m = ref.causal_mask(2, 4, pos0=2)
    assert m.tolist() == [[True, True, True, False], [True, True, True, True]]


def test_attention_single_key_returns_value():
    q, k, v = np.ones((1, 1, 4)), np.ones((1, 1, 4)), np.arange(4.0).reshape(1, 1, 4)
    assert np.allclose(ref.attention(q, k, v, 0), v)


def test_attention_is_causal():
    rng = np.random.default_rng(2)
    q, k, v = (rng.standard_normal((2, 5, 8)) for _ in range(3))
    out = ref.attention(q, k, v, 0)
    k2, v2 = k.copy(), v.copy()
    k2[:, 3:] += 100
    v2[:, 3:] -= 100  # perturb future keys: rows 0..2 must not change
    out2 = ref.attention(q, k2, v2, 0)
    assert np.allclose(out[:, :3], out2[:, :3])
    assert not np.allclose(out[:, 3:], out2[:, 3:])


def test_kv_cache_equivalence():
    w = ref.random_weights(MICRO, seed=3, std=0.15)
    toks = [1, 5, 9, 2, 50, 96, 0, 13]
    full = ref.forward(toks, w, MICRO)
    cache = ref.KVCache(MICRO)
    rows = [ref.forward(toks[:3], w, MICRO, cache)]
    rows += [ref.forward([t], w, MICRO, cache) for t in toks[3:]]
    assert np.allclose(np.concatenate(rows), full, atol=1e-10)
    assert cache.length == len(toks)


def test_forward_validation():
    w = ref.random_weights(MICRO)
    with pytest.raises(ValueError):
        ref.forward([], w, MICRO)
    with pytest.raises(ValueError):
        ref.forward([97], w, MICRO)
    with pytest.raises(ValueError):
        ref.forward(list(range(33)), w, MICRO)


def test_forward_matches_torch():
    torch = pytest.importorskip("torch")
    from conversion.convert_checkpoint import map_state_dict
    from training.model_torch import TorchGPT

    torch.manual_seed(0)
    m = TorchGPT(MICRO).eval()
    for p in m.parameters():  # larger weights so the comparison is non-trivial
        p.data.normal_(0, 0.2)
    weights, unknown = map_state_dict({k: v.numpy() for k, v in m.state_dict().items()})
    assert not unknown
    toks = [4, 8, 15, 16, 23, 42]
    with torch.no_grad():
        t_logits = m(torch.tensor([toks]))[0][0].double().numpy()
    assert np.max(np.abs(t_logits - ref.forward(toks, weights, MICRO))) < 1e-4
