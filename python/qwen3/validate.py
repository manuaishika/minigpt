"""Validate the NumPy Qwen3 engine against Hugging Face transformers.

    cd python && python -m qwen3.validate --model ../checkpoints/qwen3-0.6b --out ../benchmarks/qwen3/validation.json

Checks (all in float32; the reference loads the same bf16 checkpoint upcast to float32):
  1. tokenizer ids identical to transformers' tokenizer
  2. full-sequence logits vs Qwen3ForCausalLM (max |diff|, argmax agreement)
  3. KV-cached incremental decoding vs full-sequence recompute
  4. greedy generation: identical token sequences
"""
from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from qwen3.model import load
from qwen3.tokenizer import QwenTokenizer

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Photosynthesis converts light energy into",
    "日本の首都は",
]


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="../checkpoints/qwen3-0.6b")
    ap.add_argument("--out", default="../benchmarks/qwen3/validation.json")
    ap.add_argument("--gen-tokens", type=int, default=24)
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    ours = load(args.model)
    tok = QwenTokenizer.from_hf(args.model)
    hf_tok = AutoTokenizer.from_pretrained(args.model)
    hf = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()

    report: dict = {"model": "Qwen/Qwen3-0.6B", "reference": f"transformers {__import__('transformers').__version__} Qwen3ForCausalLM, float32, CPU",
                    "numpy": np.__version__, "platform": platform.platform(), "prompts": []}
    worst = 0.0
    for text in PROMPTS:
        ids = tok.encode(text)
        assert ids == hf_tok.encode(text), f"tokenizer mismatch on {text!r}"
        ref = hf(torch.tensor([ids])).logits[0].numpy()
        got = ours.forward(ids, all_logits=True)
        diff = float(np.max(np.abs(got - ref)))
        worst = max(worst, diff)

        cache = ours.new_cache(256)
        half = max(1, len(ids) // 2)
        rows = [ours.forward(ids[:half], cache)]
        rows += [ours.forward([t], cache) for t in ids[half:]]
        kv_diff = float(np.max(np.abs(np.stack(rows) - got[half - 1 :])))

        report["prompts"].append({
            "text": text, "tokens": len(ids), "maxAbsLogitDiff": diff,
            "argmaxAgreement": float(np.mean(got.argmax(-1) == ref.argmax(-1))),
            "maxAbsRefLogit": float(np.max(np.abs(ref))),
            "kvCacheVsFullMaxDiff": kv_diff,
        })
        print(f"{text[:32]!r:36} T={len(ids):3d} max|Δlogit|={diff:.3e} kv-vs-full={kv_diff:.3e}")

    # greedy generation, chat formatted
    prompt = tok.chat_prompt([{"role": "user", "content": "Name three primary colors."}])
    ids = tok.encode(prompt)
    t0 = time.time()
    ref_out = hf.generate(torch.tensor([ids]), max_new_tokens=args.gen_tokens, do_sample=False)[0, len(ids):].tolist()
    ref_out = ref_out[: next((i for i, t in enumerate(ref_out) if t in tok.stop_ids), len(ref_out))]  # cut at end-of-turn, as ours does
    hf_s = time.time() - t0
    from qwen3.generate import generate

    t0 = time.time()
    res = generate(ours, tok, ids, max_new_tokens=args.gen_tokens, temperature=0.0)
    our_s = time.time() - t0
    n = min(len(res.tokens), len(ref_out))
    report["greedy"] = {
        "prompt": "Name three primary colors.", "ours": tok.decode(res.tokens), "reference": hf_tok.decode(ref_out, skip_special_tokens=True),
        "identical": res.tokens[:n] == ref_out[:n] and n > 0, "tokensCompared": n,
        "oursSeconds": our_s, "referenceSeconds": hf_s,
    }
    report["maxAbsLogitDiff"] = worst
    report["passed"] = worst < 1e-3 and all(p["argmaxAgreement"] == 1.0 and p["kvCacheVsFullMaxDiff"] < 1e-3 for p in report["prompts"]) and report["greedy"]["identical"]
    print("greedy identical:", report["greedy"]["identical"], repr(report["greedy"]["ours"][:80]))
    print(f"worst max|Δlogit| = {worst:.3e}  passed={report['passed']}")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
