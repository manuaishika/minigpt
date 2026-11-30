# GPU design

All kernels are hand-written WGSL in `shaders/`, composed at runtime by
`src/gpu/pipelines/shaderTemplate.ts` and compiled once per configuration by
`PipelineCache` (compile errors are surfaced with WGSL line numbers).

## Conventions

* **Bindings**: `0` per-op uniform params, `1` shared `Step` uniform
  `{rows, pos0, total}`, `2…` tensors, `10` weight matrix `W`, `11` int8 scales.
* **Compile-time constants**: tile sizes, workgroup sizes and fusion flags
  (`HAS_BIAS`, `ACT_GELU`, `ADD_RESIDUAL`, `TRANSPOSE_B`) are emitted as WGSL
  `const`s, so dead branches are removed by the shader compiler.
* **Layouts** (all row-major, f32 unless noted):

| tensor | shape | notes |
|---|---|---|
| activations `x_a`, `x_b`, `ln`, `att` | `[ctx, D]` | ping-pong residual stream |
| `qkv` | `[ctx, 3D]` | columns `q | k | v`, head `h` at `h*hd` |
| `ff` | `[ctx, F]` | |
| KV cache per layer | `[H, ctx, hd]` ×2 | position-major inside a head |
| linear weights | `[in, out]` | GPT-2 Conv1D layout, `y = x W + b` |
| `wte` | `[V, D]` | embedding; also LM head used as `Wᵀ` |
| logits | `[V]` | last position only |

Activation buffers are sized for a full context once, so **no allocation
happens during generation**; prefill and decode reuse the same bind groups.

## Weight storage formats

`load_w(index, out_feature) -> f32` is generated per format:

| format | bytes/weight | implementation | requires |
|---|---|---|---|
| `f32` | 4 | `array<f32>` | — |
| `f16` | 2 | IEEE half pairs in `array<u32>`, `unpack2x16float` | nothing (core WGSL) |
| `f16native` | 2 | `array<f16>` native loads (same bytes as `f16`) | `shader-f16` |
| `int8` | 1 (+4 per output feature) | 4 values per `u32`, sign-extended, `× scale[out]` | — |

Only the big matrices use reduced precision; LayerNorm parameters, biases,
`wpe`, activations, accumulators and the KV cache stay f32 ("FP16 storage,
FP32 accumulation"). INT8 is symmetric per output feature: `s = max|w|/127`,
`q = round(w/s)`; for `wte` the "output feature" is the vocabulary row so the
same scales serve the embedding lookup and the tied LM head.

Decode-time matmuls are matrix–vector products whose cost is dominated by
reading weights, so halving (f16) or quartering (int8) the bytes is the main
lever on bandwidth-bound integrated GPUs like Iris Xe.

## Kernels

| kernel | file | parallelisation |
|---|---|---|
| embedding | `embedding/embedding.wgsl` | thread per (row, dim) |
| LayerNorm | `normalization/layernorm.wgsl` | workgroup per row; two-pass mean/variance; workgroup tree or subgroup reduction |
| naive matmul | `matmul/matmul_naive.wgsl` | thread per output (baseline) |
| tiled matmul | `matmul/matmul_tiled.wgsl` | BM×BN tile per workgroup, BK slabs in workgroup memory, TM×TN register blocking |
| matvec | `matmul/matvec.wgsl` | WG_X columns × WG_Y K-slices (split-K), tree reduce |
| matvec Bᵀ (LM head) | `matmul/matvec_bt.wgsl` | WG_X lanes along K × WG_Y outputs |
| KV append | `attention/kv_append.wgsl` | scatter K,V of new rows into the cache |
| fused attention | `attention/attention_fused.wgsl` | workgroup per (head, query): scores in workgroup memory, max/sum reductions, AV |
| unfused attention | `attn_scores`, `causal_mask`, `softmax`, `attn_av` | 4 dispatches, scores in a global `[H, ctx, ctx]` buffer |
| elementwise | `elementwise/elementwise.wgsl` | add, mul, scale, bias-add, GELU (2-D grid) |
| repetition penalty | `sampling/repetition_penalty.wgsl` | thread per seen token |
| argmax | `sampling/argmax.wgsl` | single workgroup, (value, index) tree reduction, lowest index wins ties |
| top-k | `sampling/topk.wgsl` | single workgroup, k rounds of argmax + knock-out on a scratch copy |

### Tiled matmul

* Workgroup `WG_X × WG_Y` computes a `BM × BN` tile (`BM = WG_Y·TM`, `BN = WG_X·TN`).
* For each `BK` slab: stage `A[BM×BK]` and `W[BK×BN]` into workgroup memory
  (coalesced along the contiguous dimension; zero-fill out of range), barrier,
  then each invocation accumulates its `TM×TN` outputs from registers.
* Invocation `(lx, ly)` owns rows `ly + i·WG_Y` and cols `lx + j·WG_X`
  (strided ownership → consecutive invocations touch consecutive addresses
  in both shared-memory reads and global stores).
* Any M, N, K (odd sizes tested); fused epilogue `+bias → GELU → +residual`.

### Fused attention

One workgroup per (head, query row). `q` is loaded once and pre-scaled by
`1/√hd`; keys are read as `vec4`. Scores for the `pos0+m+1` visible keys stay
in workgroup memory (`MAX_CTX` floats — 4 KiB at ctx 1024), followed by
max-reduce, `exp`, sum-reduce and the weighted sum of values. The causal mask
is implicit: keys after the query position are never visited. The score
matrix therefore never touches global memory, and decode attention costs
O(position) per head.

### Reductions and subgroups

`reduce_subgroup.wgsl` uses `subgroupAdd` and then one elected lane per
subgroup deposits its partial into a slot claimed with a workgroup atomic.
This avoids assuming any mapping of invocations to subgroups or any subgroup
size (Intel GPUs may use 8, 16 or 32). It is only compiled when the device
has the `subgroups` feature; the portable shared-memory path is the default.

## Execution plan (`src/gpu/model/gpuEngine.ts`)

Optimized decode pass for the tiny model = 35 dispatches in one compute pass,
one command buffer, one 4-byte readback (greedy) or `8k` bytes (top-k):

```
embedding
per layer: ln_1 · c_attn(+bias) · kv_append · attention · c_proj(+bias+residual)
           ln_2 · c_fc(+bias+GELU) · mlp.c_proj(+bias+residual)
ln_f (last row only) · lm_head (matvecBᵀ) · [repetition_penalty] · argmax | top-k
```

Kernel choice: `auto` uses matvec for 1-row decode and the tiled kernel for
prefill. The baseline plan (for benchmarking) uses the naive matmul, unfused
attention and separate bias/GELU/residual kernels.

Host work per token: write 16 bytes of `Step`, the token id(s), optional
penalty ids; record pre-built dispatches (pipelines and bind groups are
created once at load); submit; `mapAsync` the small readback buffer.

## Autotuning (`src/gpu/tuning/autotune.ts`)

Workgroup shapes are chosen by **measurement on the user's device**, not by
assumption. On engine creation (enabled in the app, cached in `localStorage`
per adapter + model shape + weight format) the autotuner times:

* 6 matvec shapes over the model's four decode projections,
* 7 LM-head (matvecBᵀ) shapes, from 32-lane reductions to thread-per-output,
* 5 tiled configurations on 64-row prefill projections,

and, for each of the three roles (decode projections, LM head, prefill), also
the **naive** kernel — so the kernel *family* is chosen by measurement too
(`autoKernels`). Timing uses timestamp queries when available (wall time
otherwise) and the fastest option wins. Every candidate is covered by the numerical self-test.
Example of why this matters, measured on the SwiftShader software adapter used
in CI: the LM-head kernel ranges from 12.8 ms (thread-per-output) to 279 ms
(64-lane reduction). On a real GPU the ranking is expected to differ, which is
exactly why it is measured. On SwiftShader the autotuner selects the naive
kernel for all three roles (barrier-heavy kernels are expensive in a CPU
emulation), which made decode 6.3× faster than the untuned defaults.

## Memory management (`src/gpu/buffers/memoryManager.ts`)

* Every buffer is allocated through the manager and tagged
  `weights | activations | kv-cache | scratch | staging | uniforms`.
* A budget (default 1 GiB, configurable in the UI) is checked **before** any
  allocation; `estimateGpuMemory()` lets the engine refuse a model up front with
  a clear message rather than failing halfway.
* `allocateChecked()` wraps creation in `out-of-memory` / `validation` /
  `internal` error scopes; engine setup ends with an error-scope check so
  asynchronous validation errors are surfaced at load time.
* `dispose()` releases everything; unloading a model frees all GPU memory.

## Device loss

`GpuRuntime` listens to `device.lost` and `uncapturederror`. Engines refuse to
run on a lost device (`DeviceLostError`). `EngineManager` re-creates the
device and engine automatically (tested by destroying the device in
`tests/browser/engine.spec.ts`).

## Timing

`GpuTimer` writes begin/end timestamps per compute pass. In normal operation
the whole forward pass is one pass → total GPU time per token. With
`profileKernels` every dispatch gets its own pass for a per-kernel breakdown
(adds pass overhead; Chrome quantises timestamps to 100 µs unless launched
with `--enable-webgpu-developer-features`). Without `timestamp-query`, no GPU
time is reported anywhere.
