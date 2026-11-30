/**
 * Model configuration. Field names match `config` in model.json and
 * python/reference/config.py (snake_case there).
 */
export interface ModelConfig {
  vocabSize: number;
  dModel: number;
  nLayers: number;
  nHeads: number;
  contextLength: number;
  dFF: number;
  layerNormEps: number;
  tiedEmbeddings: boolean;
}

export const PRESETS: Record<'tiny' | 'small' | 'gpt2', ModelConfig> = {
  tiny: { vocabSize: 8192, dModel: 256, nLayers: 4, nHeads: 4, contextLength: 256, dFF: 1024, layerNormEps: 1e-5, tiedEmbeddings: true },
  small: { vocabSize: 8192, dModel: 384, nLayers: 6, nHeads: 6, contextLength: 256, dFF: 1536, layerNormEps: 1e-5, tiedEmbeddings: true },
  gpt2: { vocabSize: 50257, dModel: 768, nLayers: 12, nHeads: 12, contextLength: 1024, dFF: 3072, layerNormEps: 1e-5, tiedEmbeddings: true },
};

export const headDim = (c: ModelConfig): number => c.dModel / c.nHeads;

export function parameterCount(c: ModelConfig): number {
  const d = c.dModel;
  const f = c.dFF;
  const perLayer = 2 * d + d * 3 * d + 3 * d + d * d + d + 2 * d + d * f + f + f * d + d;
  return c.vocabSize * d + c.contextLength * d + c.nLayers * perLayer + 2 * d + (c.tiedEmbeddings ? 0 : c.vocabSize * d);
}

/** Bytes needed for the KV cache of one sequence (f32). */
export function kvCacheBytes(c: ModelConfig, contextLength = c.contextLength): number {
  return 2 * c.nLayers * contextLength * c.dModel * 4;
}

export class ConfigError extends Error {}

export function validateConfig(raw: unknown): ModelConfig {
  if (typeof raw !== 'object' || raw === null) throw new ConfigError('config must be an object');
  const o = raw as Record<string, unknown>;
  const int = (k: string, min = 1): number => {
    const v = o[k];
    if (typeof v !== 'number' || !Number.isInteger(v) || v < min) throw new ConfigError(`config.${k} must be an integer >= ${min}, got ${String(v)}`);
    return v;
  };
  const cfg: ModelConfig = {
    vocabSize: int('vocabSize'),
    dModel: int('dModel'),
    nLayers: int('nLayers'),
    nHeads: int('nHeads'),
    contextLength: int('contextLength'),
    dFF: int('dFF'),
    layerNormEps: typeof o.layerNormEps === 'number' && o.layerNormEps > 0 ? o.layerNormEps : 1e-5,
    tiedEmbeddings: o.tiedEmbeddings === undefined ? true : Boolean(o.tiedEmbeddings),
  };
  if (cfg.dModel % cfg.nHeads !== 0) throw new ConfigError('dModel must be divisible by nHeads');
  if (!cfg.tiedEmbeddings) throw new ConfigError('untied LM head is not supported by this engine version');
  return cfg;
}
