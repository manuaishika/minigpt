"""Autoregressive generation for the NumPy Qwen3 engine.

    cd python
    python -m qwen3.generate --prompt "The capital of France is"            # raw completion
    python -m qwen3.generate --chat "Explain KV caching in one sentence."   # chat template
    python -m qwen3.generate --interactive                                  # multi-turn chat
"""
from __future__ import annotations

import argparse
import sys
import time
from dataclasses import dataclass, field

import numpy as np

from .model import KVCache, Qwen3Model
from .tokenizer import QwenTokenizer


@dataclass
class GenerationResult:
    tokens: list[int]
    text: str
    prompt_tokens: int
    prefill_s: float
    decode_s: float
    stop_reason: str
    step_ms: list[float] = field(default_factory=list)

    @property
    def decode_tokens_per_s(self) -> float:
        n = len(self.step_ms)
        return n / (sum(self.step_ms) / 1000) if n else 0.0


def sample(logits: np.ndarray, temperature: float, top_k: int, top_p: float, rng: np.random.Generator) -> int:
    """Greedy when temperature <= 0; otherwise temperature -> top-k -> top-p -> sample."""
    if temperature <= 0:
        return int(np.argmax(logits))
    z = logits.astype(np.float64) / temperature
    idx = np.argsort(-z)
    if top_k > 0:
        idx = idx[:top_k]
    p = np.exp(z[idx] - z[idx[0]])
    p /= p.sum()
    if top_p < 1.0:
        keep = int(np.searchsorted(np.cumsum(p), top_p) + 1)
        idx, p = idx[:keep], p[:keep] / p[:keep].sum()
    return int(rng.choice(idx, p=p))


def generate(
    model: Qwen3Model,
    tok: QwenTokenizer,
    prompt_ids: list[int],
    max_new_tokens: int = 128,
    temperature: float = 0.7,
    top_k: int = 20,
    top_p: float = 0.8,
    seed: int = 0,
    cache: KVCache | None = None,
    use_cache: bool = True,
    on_text=None,
) -> GenerationResult:
    """Generate with a KV cache (prefill once, then one token per step).

    use_cache=False recomputes the whole sequence every step (for benchmarking).
    """
    rng = np.random.default_rng(seed)
    stops = tok.stop_ids
    ids = list(prompt_ids)
    if use_cache:
        cache = cache or model.new_cache(len(ids) + max_new_tokens + 1)
        cache.reset()
    t0 = time.perf_counter()
    logits = model.forward(ids, cache if use_cache else None)
    prefill = time.perf_counter() - t0
    out: list[int] = []
    steps: list[float] = []
    pending = b""
    text = ""
    reason = "length"
    for _ in range(max_new_tokens):
        nxt = sample(logits, temperature, top_k, top_p, rng)
        if nxt in stops:
            reason = "stop-token"
            break
        out.append(nxt)
        # stream UTF-8 safely: hold back bytes until they form complete characters
        pending += tok.decode_bytes([nxt])
        try:
            piece = pending.decode("utf-8")
            pending = b""
        except UnicodeDecodeError:
            piece = ""
        text += piece
        if on_text and piece:
            on_text(piece)
        if len(out) == max_new_tokens:
            break
        t = time.perf_counter()
        logits = model.forward([nxt], cache) if use_cache else model.forward(ids + out)
        steps.append((time.perf_counter() - t) * 1000)
    text += pending.decode("utf-8", errors="replace")
    return GenerationResult(out, text, len(prompt_ids), prefill, sum(steps) / 1000, reason, steps)


def main() -> None:
    from .model import load

    ap = argparse.ArgumentParser(description="Qwen3 in pure NumPy")
    ap.add_argument("--model", default="../checkpoints/qwen3-0.6b")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--prompt", help="raw text completion")
    g.add_argument("--chat", help="single chat turn")
    g.add_argument("--interactive", action="store_true", help="multi-turn chat")
    ap.add_argument("--thinking", action="store_true", help="let Qwen3 think (<think>...</think>) before answering")
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=20)
    ap.add_argument("--top-p", type=float, default=0.8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    t0 = time.time()
    model = load(a.model)
    tok = QwenTokenizer.from_hf(a.model)
    print(f"[loaded Qwen3 ({model.cfg.parameter_count() / 1e6:.0f}M params) in {time.time() - t0:.1f}s]", file=sys.stderr)
    kw = dict(max_new_tokens=a.max_new_tokens, temperature=a.temperature, top_k=a.top_k, top_p=a.top_p, seed=a.seed)
    emit = lambda s: (sys.stdout.write(s), sys.stdout.flush())  # noqa: E731

    def report(r: GenerationResult) -> None:
        print(f"\n[{r.prompt_tokens} prompt tok, prefill {r.prefill_s * 1000:.0f} ms; {len(r.tokens)} new tok at "
              f"{r.decode_tokens_per_s:.1f} tok/s; stop: {r.stop_reason}]", file=sys.stderr)

    if a.interactive:
        history: list[dict] = []
        cache = model.new_cache(4096)
        while True:
            try:
                user = input("\nyou> ").strip()
            except EOFError:
                break
            if user in ("", "/exit", "/quit"):
                break
            history.append({"role": "user", "content": user})
            ids = tok.encode(tok.chat_prompt(history, thinking=a.thinking))
            print("qwen> ", end="")
            r = generate(model, tok, ids, cache=cache, on_text=emit, **kw)
            history.append({"role": "assistant", "content": r.text})
            report(r)
        return
    text = a.prompt if a.prompt is not None else tok.chat_prompt([{"role": "user", "content": a.chat or "Hello!"}], thinking=a.thinking)
    r = generate(model, tok, tok.encode(text), on_text=emit, **kw)
    report(r)


if __name__ == "__main__":
    main()
