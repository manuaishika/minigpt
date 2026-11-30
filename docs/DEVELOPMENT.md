# Development

## Prerequisites

* Node.js 20+ (22 LTS recommended) and npm
* Python 3.10+ with `numpy`, `regex`, `pytest`; `torch` (CPU) for training/conversion
* Chrome 121+ (WebGPU) for running the app

```bash
npm install
pip install numpy regex pytest
pip install torch --index-url https://download.pytorch.org/whl/cpu   # training / converter only
npx playwright install chromium                                        # browser tests
```

## Commands

| command | purpose |
|---|---|
| `npm run dev` | dev server at http://localhost:5173 |
| `npm run build` / `npm run preview` | production build in `dist/` / serve it |
| `npm run typecheck` | `tsc -b` |
| `npm run test:unit` | Vitest: CPU reference vs NumPy fixtures, tokenizer parity, model format, sampling |
| `npm run test:python` | pytest: NumPy reference, tokenizer, model format, PyTorch parity |
| `npm run test:browser` | Playwright: GPU self-test (all kernels + model), generation, KV cache, cancellation, device loss, CPU fallback, budgets, UI |
| `npm run test:all` | everything above + build |
| `npm run bench` | headless benchmark suite → `benchmarks/results/` |
| `npm run fixtures` | regenerate numerical fixtures from the NumPy reference |
| `npm run train` | prepare data, train tokenizer, train the tiny model (CPU) |
| `npm run convert` | convert the trained checkpoint into `public/models/tiny-shakespeare` |
| `npm run import:gpt2` | download + import GPT-2 small into `public/models/gpt2` (249 MB, not in git) |

### Browser tests on your real GPU

By default Playwright uses the SwiftShader software adapter so tests run
anywhere. To run against your GPU (e.g. Intel Iris Xe through Direct3D 12):

```powershell
$env:IRIS_GPU="hardware"; $env:IRIS_BROWSER_CHANNEL="chrome"; npm run test:browser
```

## Repository layout

```
shaders/              WGSL kernels (matmul, attention, normalization, activation, elementwise, embedding, sampling)
src/gpu/              runtime, memory manager, pipeline cache, kernels, engine, profiler, autotuner, self-test
src/cpu/reference/    TypeScript reference ops + CPU engine
src/core/             config, model format, tokenizer, sampling, generation, engine manager
src/benchmark/        benchmark suite and statistics
src/app/              React UI
harness/, harness.html  page that exposes engine modules to Playwright
python/               NumPy reference, tokenizer, training, converters, fixture generation, tests
public/models/        bundled model(s); public/fixtures/  numerical fixtures
tests/unit, tests/browser   Vitest and Playwright suites
docs/                 design documentation
```

## Adding a kernel

1. Write `shaders/<area>/<name>.wgsl` following the binding conventions in GPU_DESIGN.md.
2. Add a factory in `src/gpu/kernels/kernels.ts` (pipeline + bind group + grid function).
3. Add a host wrapper in `KernelRunner` and a CPU reference in `src/cpu/reference/ops.ts`.
4. Add a `SelfTestCase` in `src/gpu/selftest/gpuSelfTest.ts` with a documented tolerance.
5. Only then optimise, and keep the self-test green.

## Retraining the tiny model

```bash
cd python
python -m datasets.prepare                      # download (sha256-checked), BPE 8192, tokenise
python -m training.train --preset tiny --config default   # ~12 min on a 4-core CPU
python -m conversion.convert_checkpoint ../checkpoints/tiny-default/ckpt.pt \
    --tokenizer datasets/cache/tokenizer.json --out ../public/models/tiny-shakespeare --dtype f32
python -m tests.gen_fixtures                    # refresh fixtures that depend on the shipped model
```
