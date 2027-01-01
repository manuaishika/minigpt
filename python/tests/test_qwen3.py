"""Tests for the NumPy Qwen3 engine.

The model tests build a tiny random-weight Qwen3 with Hugging Face transformers
and compare logits, so they need no checkpoint download. Tokenizer tests run
only when the real Qwen3 tokenizer has been downloaded (checkpoints/qwen3-0.6b).
"""
from pathlib import Path

import numpy as np
import pytest

from qwen3.config import Qwen3Config
from qwen3.generate import generate, sample
from qwen3.model import Qwen3Model, apply_rope, rms_norm, rope_tables
from qwen3.weights import bf16_to_f32, f32_to_bf16, load_safetensors, save_safetensors

CKPT = Path(__file__).resolve().parents[2] / "checkpoints" / "qwen3-0.6b"
TINY = dict(vocab_size=300, hidden_size=64, intermediate_size=96, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=16, rms_norm_eps=1e-6, rope_theta=10000.0, max_position_embeddings=128,
            tie_word_embeddings=True)


@pytest.fixture(scope="module")
def tiny():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    hf_cfg = transformers.Qwen3Config(**TINY, attention_bias=False, use_sliding_window=False)
    hf = transformers.Qwen3ForCausalLM(hf_cfg).eval()
    with torch.no_grad():
        for p in hf.parameters():  # larger than default init so the comparison is non-trivial
            p.normal_(0, 0.3) if p.dim() > 1 else p.uniform_(0.5, 1.5)
    sd = {k: v.detach().numpy() for k, v in hf.state_dict().items()}
    return hf, Qwen3Model.from_state_dict(Qwen3Config(**TINY), sd)


def test_parameter_count_matches_published_model():
    c = Qwen3Config()
    assert c.parameter_count() == 596_049_920
    assert c.parameter_count() - c.vocab_size * c.hidden_size == 440_467_456  # "0.44B non-embedding"


def test_bf16_roundtrip_and_safetensors(tmp_path):
    x = np.array([1.0, -2.5, 3.0, 0.0, -0.0, 65280.0], np.float32)
    assert np.array_equal(bf16_to_f32(f32_to_bf16(x)), x)  # exactly representable values survive
    y = np.random.default_rng(0).standard_normal((7, 5)).astype(np.float32)
    assert np.max(np.abs(bf16_to_f32(f32_to_bf16(y)) - y) / np.abs(y)) <= 2 ** -8
    save_safetensors(tmp_path / "a.safetensors", {"w": y, "b": x}, bf16=False)
    save_safetensors(tmp_path / "b.safetensors", {"w": y}, bf16=True)
    assert np.array_equal(load_safetensors(tmp_path / "a.safetensors")["w"], y)
    assert np.allclose(load_safetensors(tmp_path / "b.safetensors")["w"], y, rtol=2 ** -8)


def test_rms_norm_and_rope_properties():
    x = np.random.default_rng(1).standard_normal((3, 16)).astype(np.float32) * 5
    y = rms_norm(x, np.ones(16, np.float32), 1e-6)
    assert np.allclose(np.sqrt(np.mean(y ** 2, -1)), 1, atol=1e-4)
    cos, sin = rope_tables(np.arange(4), 16, 10000.0)
    q = np.random.default_rng(2).standard_normal((1, 4, 16)).astype(np.float32)
    r = apply_rope(q, cos, sin)
    assert np.allclose(np.linalg.norm(r, axis=-1), np.linalg.norm(q, axis=-1), atol=1e-5)  # rotation preserves norm
    assert np.allclose(r[:, 0], q[:, 0])  # position 0 is unrotated


def test_logits_match_transformers(tiny):
    import torch

    hf, ours = tiny
    ids = [5, 17, 299, 0, 42, 42, 7, 150, 3]
    with torch.no_grad():
        ref = hf(torch.tensor([ids])).logits[0].numpy()
    got = ours.forward(ids, all_logits=True)
    assert np.max(np.abs(got - ref)) < 1e-4
    assert np.array_equal(got.argmax(-1), ref.argmax(-1))


def test_kv_cache_matches_full_sequence(tiny):
    _, m = tiny
    ids = [1, 2, 3, 50, 60, 70, 80, 90, 100, 110]
    full = m.forward(ids, all_logits=True)
    cache = m.new_cache(32)
    rows = [m.forward(ids[:4], cache)] + [m.forward([t], cache) for t in ids[4:]]
    assert np.max(np.abs(np.stack(rows) - full[3:])) < 1e-4
    assert cache.length == len(ids)
    with pytest.raises(ValueError, match="capacity"):
        m.forward(list(range(30)), cache)


def test_forward_validation(tiny):
    _, m = tiny
    with pytest.raises(ValueError):
        m.forward([])
    with pytest.raises(ValueError):
        m.forward([300])


def test_checkpoint_mismatch_is_rejected(tiny):
    hf, _ = tiny
    sd = {k: v.detach().numpy() for k, v in hf.state_dict().items()}
    sd.pop("model.layers.0.self_attn.k_norm.weight")
    with pytest.raises(ValueError, match="missing"):
        Qwen3Model.from_state_dict(Qwen3Config(**TINY), sd)


class _ByteTok:
    """Minimal tokenizer stand-in for generation tests on the tiny model."""
    stop_ids = {299}

    def decode_bytes(self, ids):
        return bytes(i % 128 for i in ids)


def test_generation_with_and_without_cache_is_identical(tiny):
    _, m = tiny
    a = generate(m, _ByteTok(), [1, 2, 3], max_new_tokens=12, temperature=0, use_cache=True)
    b = generate(m, _ByteTok(), [1, 2, 3], max_new_tokens=12, temperature=0, use_cache=False)
    assert a.tokens == b.tokens and len(a.tokens) > 0


def test_sampling():
    rng = np.random.default_rng(0)
    lg = np.array([1.0, 3.0, 2.0, 0.5])
    assert sample(lg, 0, 0, 1, rng) == 1
    assert all(sample(lg, 1.0, 1, 1.0, rng) == 1 for _ in range(50))  # top-k 1 == greedy
    assert all(sample(lg, 1.0, 2, 1.0, rng) in (1, 2) for _ in range(200))
    assert all(sample(lg, 1.0, 0, 0.6, rng) in (1, 2) for _ in range(200))  # nucleus


@pytest.mark.skipif(not (CKPT / "tokenizer.json").exists(), reason="Qwen3 tokenizer not downloaded (see docs/QWEN3.md)")
def test_tokenizer_matches_transformers():
    transformers = pytest.importorskip("transformers")
    from qwen3.tokenizer import QwenTokenizer

    ours = QwenTokenizer.from_hf(CKPT)
    ref = transformers.AutoTokenizer.from_pretrained(str(CKPT))
    for s in ["Hello, world!", "  spaces\n\nnew\tlines ", "café 日本語 🙂", "<|im_start|>user\nhi<|im_end|>", "x**2  # c\r\n", ""]:
        assert ours.encode(s) == ref.encode(s)
    msgs = [{"role": "user", "content": "2+2?"}]
    assert ours.chat_prompt(msgs) == ref.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
