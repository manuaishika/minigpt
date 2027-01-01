/**
 * App-wide singletons: the engine manager and the generation stats history.
 * Small hand-rolled stores (useSyncExternalStore) keep dependencies minimal.
 */
import { useSyncExternalStore } from 'react';
import { EngineManager, type ManagerState } from '../../core/engineManager';
import type { GenerationStats, TokenEvent } from '../../core/generation/generator';

export const manager = new EngineManager();
if (typeof window !== 'undefined') (window as unknown as { irisManager: EngineManager }).irisManager = manager;

let managerState = manager.state;
const managerListeners = new Set<() => void>();
manager.subscribe((s) => {
  managerState = s;
  managerListeners.forEach((l) => l());
});

export function useManager(): ManagerState {
  return useSyncExternalStore(
    (cb) => (managerListeners.add(cb), () => managerListeners.delete(cb)),
    () => managerState,
  );
}

export interface StatsEntry extends GenerationStats {
  at: string;
  memory: { weights: number; activations: number; kv: number; scratch: number; total: number };
}

let history: StatsEntry[] = [];
const historyListeners = new Set<() => void>();
export function pushStats(e: StatsEntry): void {
  history = [e, ...history].slice(0, 50);
  historyListeners.forEach((l) => l());
}
export function useStatsHistory(): StatsEntry[] {
  return useSyncExternalStore(
    (cb) => (historyListeners.add(cb), () => historyListeners.delete(cb)),
    () => history,
  );
}

export interface ModelEntry {
  id: string;
  path: string;
  name: string;
  description: string;
  kind: 'trained' | 'test';
}

export async function fetchModelIndex(): Promise<ModelEntry[]> {
  const r = await fetch('./models/index.json');
  if (!r.ok) throw new Error(`models/index.json: HTTP ${r.status}`);
  return (await r.json()).models;
}

export const fmtBytes = (b: number): string =>
  b >= 2 ** 30 ? `${(b / 2 ** 30).toFixed(2)} GiB` : b >= 2 ** 20 ? `${(b / 2 ** 20).toFixed(1)} MiB` : b >= 1024 ? `${(b / 1024).toFixed(1)} KiB` : `${b} B`;
export const fmtMs = (ms: number | undefined): string => (ms === undefined || Number.isNaN(ms) ? '—' : ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : ms >= 100 ? `${ms.toFixed(0)} ms` : ms >= 10 ? `${ms.toFixed(1)} ms` : `${ms.toFixed(2)} ms`);

export function download(name: string, content: string, type: string): void {
  const url = URL.createObjectURL(new Blob([content], { type }));
  const a = document.createElement('a');
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------------------------------------------------------------- transcript

/** The current Studio document: prompt ids + generated token events (shared with Interpret). */
export interface Transcript {
  /** Full token sequence of the document (prompt segments and generated tokens, in order). */
  ids: number[];
  events: TokenEvent[];
  running: boolean;
  rev: number;
}
let transcript: Transcript = { ids: [], events: [], running: false, rev: 0 };
const transcriptListeners = new Set<() => void>();
export function setTranscript(patch: Partial<Transcript>): void {
  transcript = { ...transcript, ...patch, rev: transcript.rev + 1 };
  transcriptListeners.forEach((l) => l());
}
export function getTranscript(): Transcript {
  return transcript;
}
export function useTranscript(): Transcript {
  return useSyncExternalStore(
    (cb) => (transcriptListeners.add(cb), () => transcriptListeners.delete(cb)),
    () => transcript,
  );
}

export type PageId = 'playground' | 'interpret' | 'qwen3' | 'performance' | 'bench' | 'hardware' | 'arch' | 'models';
export function navigate(p: PageId): void {
  location.hash = p;
}
