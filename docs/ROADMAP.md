# Roadmap

## Done

* GPT-2 style engine on WebGPU with KV cache, fused/unfused attention, naive/tiled/matvec matmuls, fused epilogues.
* FP32 baseline, FP16 storage (portable + native), INT8 per-channel weights (experimental), all independently tested.
* Subgroup reductions (optional), per-kernel timestamp profiling, measured autotuning.
* GPT-2 small (124M) import, validated against Hugging Face `transformers` (tokenizer ids identical, logits within 9e-5 in f32).

## Next

1. **Record Iris Xe results**: run `npm run test:browser` and `npm run bench -- --full` with `IRIS_GPU=hardware` on the target laptop and commit the JSON/CSV.
2. **f16 activations / native f16 math** in matvec when `shader-f16` is present (currently f16 is used for weight storage only).
3. **Vectorised weight loads** (`vec4<f32>` / packed `vec2<f16>` per invocation) in matvec to cut instruction count on bandwidth-bound decode.
4. **Flash-style tiled attention for prefill** (currently one workgroup per query row; fine for ctx ≤ 1024).
5. **Web Worker execution** so the CPU fallback never blocks the UI thread (GPU path is already asynchronous).
6. **INT4 / group-wise quantization** with per-group scales; perplexity evaluation harness to quantify quality loss.
7. **Batch > 1** (speculative decoding needs it; a small draft model could reuse this engine).
8. Larger context via a KV-cache paging scheme instead of one `[H, ctx, hd]` buffer per layer.

## Deliberately not done

* Speculative decoding (needs a draft model and batch support — see above).
* Training in the browser.
* Claims about Iris Xe performance: no measurements from that GPU exist in this repository yet.
