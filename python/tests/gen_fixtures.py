"""Generate deterministic fixtures consumed by the TypeScript test suites.

    cd python && python -m tests.gen_fixtures

Outputs (all under public/fixtures/):
  ops.json                    op-level reference results (float64 NumPy)
  micro-model/                random-weight model with odd dims (V=97, D=48, H=3, F=80)
  micro-model/expected.json   reference logits for prefill + incremental decoding
  tokenizer_cases.json        tokenizer parity cases for the shipped tokenizer
  tiny_expected.json          last-token logits of the shipped model for a fixed prompt
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

from conversion.model_format import read_model, write_model
from reference import numpy_gpt as ref
from reference.config import GPTConfig
from tokenizer.bpe import ByteBPETokenizer

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "public" / "fixtures"
SHIPPED = ROOT / "public" / "models" / "tiny-shakespeare"

MICRO = GPTConfig(vocab_size=97, d_model=48, n_layers=2, n_heads=3, context_length=32, d_ff=80)


def lst(a: np.ndarray) -> list:
    return np.asarray(a, dtype=np.float64).round(10).tolist()


def b64f32(a: np.ndarray) -> str:
    return base64.b64encode(np.asarray(a, dtype="<f4").tobytes()).decode()


def ops_fixture(rng: np.random.Generator) -> dict:
    a = rng.standard_normal((5, 7))
    b = rng.standard_normal((7, 3))
    x = rng.standard_normal((3, 10)) * 3
    g = rng.standard_normal(10)
    be = rng.standard_normal(10)
    q = rng.standard_normal((2, 3, 4))
    k = rng.standard_normal((2, 5, 4))
    v = rng.standard_normal((2, 5, 4))
    return {
        "matmul": {"a": lst(a), "b": lst(b), "out": lst(ref.matmul(a, b))},
        "layerNorm": {"x": lst(x), "gamma": lst(g), "beta": lst(be), "eps": 1e-5, "out": lst(ref.layer_norm(x, g, be, 1e-5))},
        "gelu": {"x": lst(x), "out": lst(ref.gelu(x))},
        "softmax": {"x": lst(x), "out": lst(ref.softmax(x))},
        # 3 queries at absolute positions 2,3,4 attending to 5 cached keys
        "attention": {"q": lst(q), "k": lst(k), "v": lst(v), "pos0": 2, "out": lst(ref.attention(q, k, v, 2))},
    }


def micro_model() -> None:
    out = FIX / "micro-model"
    w = ref.random_weights(MICRO, seed=7, std=0.15)
    write_model(out, MICRO, w, None, dtype="f32", name="micro-test",
                description="Random weights for numerical tests only. Not a language model.", provenance={"source": "random", "seed": 7})
    cfg, w, _ = read_model(out)
    tokens = [3, 96, 0, 41, 41, 7, 88, 12, 5, 60, 1]
    full = ref.forward(tokens, w, cfg)
    cache = ref.KVCache(cfg)
    prefill_len = 6
    steps = [ref.forward(tokens[:prefill_len], w, cfg, cache)[-1]]
    for t in tokens[prefill_len:]:
        steps.append(ref.forward([t], w, cfg, cache)[-1])
    assert np.allclose(np.stack(steps)[1:], full[prefill_len:], atol=1e-9), "numpy KV cache mismatch"
    (out / "expected.json").write_text(json.dumps({
        "tokens": tokens,
        "fullLogits": b64f32(full),  # [T, V] float32
        "prefillLength": prefill_len,
        "note": "logits computed by python/reference/numpy_gpt.py in float64, stored as float32",
    }))


def shipped_fixtures() -> None:
    if not (SHIPPED / "model.json").exists():
        print("shipped model not found; skipping tokenizer/tiny fixtures")
        return
    tok = ByteBPETokenizer.load(SHIPPED / "tokenizer.json")
    texts = [
        "", "Hello, world!", "ROMEO:\nBut soft, what light through yonder window breaks?",
        "  multiple   spaces\n\n\nand newlines\t\ttabs ", "Numbers 1234567 and 3.14159",
        "Unicode: café naïve 日本語 🙂 — “quotes”", "they're we've I'll it's 'tis",
        "end of text<|endoftext|>new doc", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
    ]
    cases = [{"text": t, "ids": tok.encode(t)} for t in texts]
    for c in cases:
        assert tok.decode(c["ids"]) == c["text"]
    (FIX / "tokenizer_cases.json").write_text(json.dumps(cases, ensure_ascii=False, indent=0))

    cfg, w, _ = read_model(SHIPPED)
    prompt = "KING HENRY:\nWhat say you to the"
    ids = tok.encode(prompt)
    logits = ref.forward(ids, w, cfg)[-1]
    (FIX / "tiny_expected.json").write_text(json.dumps({"prompt": prompt, "tokens": ids, "lastLogits": b64f32(logits),
                                                        "argmax": int(logits.argmax())}))


def main() -> None:
    FIX.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(1234)
    (FIX / "ops.json").write_text(json.dumps(ops_fixture(rng)))
    micro_model()
    shipped_fixtures()
    print("fixtures written to", FIX)


if __name__ == "__main__":
    main()
