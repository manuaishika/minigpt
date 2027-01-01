# Qwen3-0.6B in pure NumPy

`python/qwen3/` is a second, independent inference engine in this repository. It runs
[Qwen/Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B) (596M parameters) with NumPy only.
PyTorch and `transformers` are used **only** to validate it.

## Results

Measured in this project's build container (4 vCPU cloud machine, float32, NumPy 2.5).
Raw data: [`benchmarks/qwen3/validation.json`](../benchmarks/qwen3/validation.json),
[`benchmarks/qwen3/benchmark.json`](../benchmarks/qwen3/benchmark.json).

| check | result |
|---|---|
| max \|logit difference\| vs `transformers` Qwen3ForCausalLM (float32), 4 prompts | **7.3 × 10⁻⁵** (logits reach ±24) |
| top-1 agreement | 100 % of positions |
| KV-cached decoding vs full recompute | ≤ 7.3 × 10⁻⁵ |
| greedy chat generation vs `transformers.generate` | identical tokens |
| tokenizer ids vs Hugging Face tokenizer | identical on all test strings (Unicode, emoji, code, special tokens) |
| chat template vs `apply_chat_template` | identical text (with and without thinking) |

| decoding (48-token prompt, greedy) | speed |
|---|---|
| NumPy engine, KV cache | **16.2 tok/s** (61.8 ms/token median) |
| NumPy engine, end-to-end incl. prefill (32 tokens) | 14.3 tok/s |
| NumPy engine, no KV cache (recompute every step) | 2.7 tok/s → KV cache is **6.05× faster** |
| `transformers` float32 on the same CPU, end-to-end | 8.2 tok/s |

Numbers depend heavily on the CPU and the BLAS library NumPy uses; rerun with `npm run qwen3:bench`.

## Run it

```bash
pip install numpy regex
npm run qwen3:download                     # 1.5 GB from Hugging Face -> checkpoints/qwen3-0.6b
npm run qwen3:chat                         # interactive multi-turn chat
```

```bash
cd python
python -m qwen3.generate --chat "Explain KV caching in one sentence."
python -m qwen3.generate --chat "What is 17 * 23?" --thinking      # let Qwen3 reason in <think>…</think>
python -m qwen3.generate --prompt "The capital of France is" --temperature 0
```

Validation and benchmarks additionally need `torch` (CPU) and `transformers>=4.51`:

```bash
npm run qwen3:validate                     # -> benchmarks/qwen3/validation.json
npm run qwen3:bench                        # -> benchmarks/qwen3/benchmark.json
```

## Architecture

Per decoder layer (28 layers, d = 1024):

```
h = RMSNorm(x) · w_in
q = h Wq → 16 heads × 128 → per-head RMSNorm (q_norm) → RoPE
k = h Wk →  8 heads × 128 → per-head RMSNorm (k_norm) → RoPE
v = h Wv →  8 heads × 128
a = softmax(q kᵀ / √128 + causal mask) v          # each K/V head serves 2 query heads (GQA)
x = x + a Wo
x = x + (SiLU(h' W_gate) ⊙ h' W_up) W_down,  h' = RMSNorm(x) · w_post
logits = RMSNorm(x) · w_final · Eᵀ                  # tied embedding, vocab 151,936
```

| component | implementation notes |
|---|---|
| weights | `weights.py` memory-maps `model.safetensors` and widens bfloat16 exactly (`uint16 << 16` viewed as float32) — no `safetensors` package |
| linear layers | stored transposed `[in, out]` and contiguous so each projection is one BLAS call; gate and up are fused into one `[1024, 6144]` matrix |
| RMSNorm | `x / sqrt(mean(x²) + 1e-6) · w`, float32 |
| RoPE | θ = 1,000,000, "rotate half" layout, tables computed per call for the absolute positions |
| attention | query heads reshaped to `[Hkv, 2, T, hd]` so the 8 K/V heads are shared without copying; causal mask only when more than one query |
| SiLU | `x · ½(1 + tanh(x/2))` (identical to `x·σ(x)`, cannot overflow) |
| KV cache | preallocated `[8, capacity, 128]` float32 per layer for K and V (896 MiB at 4,096 tokens); prefill writes T rows, decode appends one |
| LM head | only the last position is projected during generation (155M-parameter matrix) |
| tokenizer | Hugging Face `tokenizer.json` converted into this repo's `ByteBPETokenizer`: GPT-2 byte mapping, merges as id triples, all 26 added tokens split out whole, NFC normalisation, Qwen's pre-tokenisation regex |
| sampling | greedy / temperature / top-k / top-p with a seeded NumPy RNG; stops at `<|im_end|>` or `<|endoftext|>`; UTF-8-safe streaming |

## Files

| file | purpose |
|---|---|
| `python/qwen3/config.py` | `Qwen3Config` from `config.json`, parameter count |
| `python/qwen3/weights.py` | safetensors reader/writer, bfloat16 ↔ float32 |
| `python/qwen3/model.py` | forward pass, KV cache, checkpoint validation |
| `python/qwen3/tokenizer.py` | Qwen2 BPE + chat template |
| `python/qwen3/generate.py` | sampling loop and CLI (`--prompt`, `--chat`, `--interactive`, `--thinking`) |
| `python/qwen3/validate.py` | comparison with `transformers` |
| `python/qwen3/bench.py` | prefill / decode benchmarks, KV cache on/off |
| `python/qwen3/download.py` | fetch weights from Hugging Face |
| `python/tests/test_qwen3.py` | parity with `transformers` on a tiny random Qwen3 (no download needed), KV cache, sampling, tokenizer |

## Limits

* float32 only: 2.2 GiB of weights in RAM. bfloat16/int8 weight storage would halve or quarter that.
* Single sequence (batch 1), CPU only. The WebGPU engine on the website runs the GPT-2-style model, not Qwen3: Qwen3 needs RMSNorm, RoPE, GQA and SwiGLU kernels, and its 1.2 GB of f16 weights are beyond what a page should download by default.
* Plain user/assistant/system turns; tool calls and images from the full chat template are not implemented.
