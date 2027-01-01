"""Benchmark the NumPy Qwen3 engine: prefill, decode with/without KV cache.

    cd python && python -m qwen3.bench --out ../benchmarks/qwen3/benchmark.json [--with-hf]

Method: greedy decoding so every run does identical work; one warm-up run is
discarded; per-token times are wall-clock medians (time.perf_counter around
model.forward). Without the KV cache every step recomputes the whole sequence.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from qwen3.generate import generate
from qwen3.model import load
from qwen3.tokenizer import QwenTokenizer

PROMPT = (
    "Large language models generate text one token at a time. During decoding, each new token "
    "attends to every previous token, so caching the attention keys and values avoids recomputing them. "
    "Explain, step by step, why this makes generation faster:"
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="../checkpoints/qwen3-0.6b")
    ap.add_argument("--out", default="../benchmarks/qwen3/benchmark.json")
    ap.add_argument("--new-tokens", type=int, default=32)
    ap.add_argument("--with-hf", action="store_true", help="also time transformers (PyTorch CPU) for context")
    a = ap.parse_args()

    t0 = time.time()
    model = load(a.model)
    load_s = time.time() - t0
    tok = QwenTokenizer.from_hf(a.model)
    ids = tok.encode(PROMPT)
    res: dict = {
        "model": "Qwen/Qwen3-0.6B", "parameters": model.cfg.parameter_count(), "dtype": "float32",
        "promptTokens": len(ids), "newTokens": a.new_tokens, "loadSeconds": load_s,
        "cpu": platform.processor() or platform.machine(), "cpuCount": os.cpu_count(),
        "numpy": np.__version__, "platform": platform.platform(),
        "weightBytes": sum(l.wq.nbytes + l.wk.nbytes + l.wv.nbytes + l.wo.nbytes + l.w_gate_up.nbytes + l.w_down.nbytes for l in model.layers) + model.embed.nbytes,
    }

    def run(use_cache: bool) -> dict:
        generate(model, tok, ids, max_new_tokens=4, temperature=0, use_cache=use_cache)  # warm-up
        r = generate(model, tok, ids, max_new_tokens=a.new_tokens, temperature=0, use_cache=use_cache)
        med = statistics.median(r.step_ms)
        return {"prefillMs": r.prefill_s * 1000, "decodeMedianMsPerToken": med, "decodeMeanMsPerToken": statistics.mean(r.step_ms),
                "decodeTokensPerSecond": 1000 / med, "steps": len(r.step_ms), "text": r.text, "tokens": r.tokens}

    res["kvCache"] = run(True)
    print(f"KV cache:    prefill {res['kvCache']['prefillMs']:.0f} ms, decode {res['kvCache']['decodeMedianMsPerToken']:.1f} ms/token ({res['kvCache']['decodeTokensPerSecond']:.2f} tok/s)")
    res["noCache"] = run(False)
    print(f"no cache:    decode {res['noCache']['decodeMedianMsPerToken']:.1f} ms/token ({res['noCache']['decodeTokensPerSecond']:.2f} tok/s)")
    res["kvCacheSpeedup"] = res["noCache"]["decodeMedianMsPerToken"] / res["kvCache"]["decodeMedianMsPerToken"]
    res["sameTokens"] = res["kvCache"]["tokens"] == res["noCache"]["tokens"]
    res["kvCacheBytesAt4096"] = model.new_cache(4096).nbytes()
    print(f"KV-cache speed-up {res['kvCacheSpeedup']:.2f}x, identical tokens: {res['sameTokens']}")

    if a.with_hf:
        import torch
        from transformers import AutoModelForCausalLM

        torch.set_grad_enabled(False)
        hf = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).eval()
        x = torch.tensor([ids])
        hf.generate(x, max_new_tokens=4, do_sample=False)
        t = time.perf_counter()
        hf(x)
        pre = (time.perf_counter() - t) * 1000
        t = time.perf_counter()
        out = hf.generate(x, max_new_tokens=a.new_tokens, do_sample=False, min_new_tokens=a.new_tokens)
        total = time.perf_counter() - t
        n = out.shape[1] - x.shape[1]
        res["transformers"] = {"version": __import__("transformers").__version__, "torch": torch.__version__, "threads": torch.get_num_threads(),
                               "prefillMs": pre, "endToEndTokensPerSecond": n / total, "note": "generate() wall time incl. prefill; float32 CPU"}
        print(f"transformers: prefill {pre:.0f} ms, {n / total:.2f} tok/s end-to-end")

    for k in ("kvCache", "noCache"):
        res[k].pop("tokens")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
