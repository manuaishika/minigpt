import { useEffect, useState } from 'react';
import { loadModelFromUrl } from '../core/model/modelFormat';
import { BackendBadge } from './components/BackendBadge';
import { ErrorBoundary } from './components/ErrorBoundary';
import { fetchModelIndex, manager, useManager } from './hooks/store';
import { ArchitecturePage } from './pages/ArchitecturePage';
import { BenchmarkPage } from './pages/BenchmarkPage';
import { HardwarePage } from './pages/HardwarePage';
import { ModelsPage } from './pages/ModelsPage';
import { PerformancePage } from './pages/PerformancePage';
import { PlaygroundPage } from './pages/PlaygroundPage';

const PAGES = [
  { id: 'playground', label: 'Playground', ico: '▸', el: <PlaygroundPage /> },
  { id: 'hardware', label: 'Hardware', ico: '◧', el: <HardwarePage /> },
  { id: 'performance', label: 'Performance', ico: '◔', el: <PerformancePage /> },
  { id: 'bench', label: 'Benchmark Lab', ico: '≋', el: <BenchmarkPage /> },
  { id: 'arch', label: 'Architecture', ico: '⌬', el: <ArchitecturePage /> },
  { id: 'models', label: 'Models', ico: '◫', el: <ModelsPage /> },
] as const;

let booted = false;
async function boot(): Promise<void> {
  if (booted) return;
  booted = true;
  const params = new URLSearchParams(location.search);
  const prefer = params.get('backend') === 'cpu' ? 'cpu' : 'webgpu';
  try {
    const index = await fetchModelIndex();
    const def = index.find((m) => m.id === (params.get('model') ?? 'tiny-shakespeare')) ?? index[0];
    manager.autotune = params.get('autotune') !== '0';
    await manager.initGpu();
    await manager.load(await loadModelFromUrl(def.path), prefer);
  } catch (e) {
    console.error(e);
  }
}

export function App() {
  const initial = (location.hash.slice(1) || 'playground') as (typeof PAGES)[number]['id'];
  const [page, setPage] = useState<(typeof PAGES)[number]['id']>(PAGES.some((p) => p.id === initial) ? initial : 'playground');
  const s = useManager();
  useEffect(() => {
    void boot();
  }, []);
  useEffect(() => {
    location.hash = page;
  }, [page]);
  const current = PAGES.find((p) => p.id === page)!;
  return (
    <div className="app">
      <nav className="sidebar">
        <div className="brand">
          <h1>
            <span>IRIS</span>-GPT
          </h1>
          <p>WebGPU Transformer engine</p>
        </div>
        {PAGES.map((p) => (
          <button key={p.id} className={`nav-item ${p.id === page ? 'active' : ''}`} onClick={() => setPage(p.id)} data-testid={`nav-${p.id}`}>
            <span className="ico">{p.ico}</span>
            {p.label}
          </button>
        ))}
        <div className="spacer" />
        <div className="foot">WGSL kernels · KV cache · f32/f16/int8</div>
      </nav>
      <div className="main">
        <header className="topbar">
          <div className="title">{current.label}</div>
          <div className="grow" />
          <span className="muted small" data-testid="model-name">
            {s.model ? `${s.model.manifest.name} · ${(s.model.manifest.parameterCount / 1e6).toFixed(2)}M params` : 'no model loaded'}
          </span>
          <BackendBadge />
        </header>
        <div className="content">
          {s.fallbackReason && (
            <div className="banner warn" style={{ maxWidth: 1200, margin: '0 auto 18px' }} data-testid="fallback-banner">
              <b>CPU fallback active.</b> Computation is running on the CPU (TypeScript reference engine), not the GPU. Reason: {s.fallbackReason}
            </div>
          )}
          {s.error && (
            <div className="banner err" style={{ maxWidth: 1200, margin: '0 auto 18px' }}>
              {s.error}
            </div>
          )}
          <ErrorBoundary resetKey={page}>{current.el}</ErrorBoundary>
        </div>
      </div>
    </div>
  );
}
