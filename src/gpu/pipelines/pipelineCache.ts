/**
 * Compiles composed WGSL into compute pipelines once and caches them by
 * (shader, defines, weight format, reduce mode). Compilation errors are
 * reported with the WGSL compiler's messages and line numbers.
 */
import type { GpuRuntime } from '../runtime/gpuRuntime';
import { type ComposeOptions, composeShader, shaderKey } from './shaderTemplate';

export class ShaderCompileError extends Error {}

export class PipelineCache {
  private readonly cache = new Map<string, Promise<GPUComputePipeline>>();
  compileCount = 0;
  constructor(private readonly runtime: GpuRuntime) {}

  get(path: string, opts: ComposeOptions = {}): Promise<GPUComputePipeline> {
    const key = shaderKey(path, opts);
    let p = this.cache.get(key);
    if (!p) {
      p = this.compile(path, opts, key);
      this.cache.set(key, p);
      p.catch(() => this.cache.delete(key));
    }
    return p;
  }

  private async compile(path: string, opts: ComposeOptions, key: string): Promise<GPUComputePipeline> {
    const device = this.runtime.device;
    const code = composeShader(path, opts);
    const module = device.createShaderModule({ label: key, code });
    const info = await module.getCompilationInfo();
    const errors = info.messages.filter((m) => m.type === 'error');
    if (errors.length) {
      const lines = code.split('\n');
      throw new ShaderCompileError(
        `WGSL compile error in ${key}:\n` + errors.map((m) => `  line ${m.lineNum}: ${m.message}\n    > ${lines[m.lineNum - 1] ?? ''}`).join('\n'),
      );
    }
    this.compileCount++;
    try {
      return await device.createComputePipelineAsync({ label: key, layout: 'auto', compute: { module, entryPoint: 'main' } });
    } catch (e) {
      throw new ShaderCompileError(`pipeline creation failed for ${key}: ${(e as Error).message}`);
    }
  }
}
