import { useEffect, useState } from 'react';
import { BackendBadge } from './components/BackendBadge';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Telemetry } from './components/Telemetry';
import { type PageId, fetchModelIndex, manager, navigate, useManager } from './hooks/store';
import { ArchitecturePage } from './pages/ArchitecturePage';
import { BenchmarkPage } from './pages/BenchmarkPage';
import { HardwarePage } from './pages/HardwarePage';
import { InterpretPage } from './pages/InterpretPage';
import { ModelsPage } from './pages/ModelsPage';
import { PerformancePage } from './pages/PerformancePage';
import { PlaygroundPage } from './pages/PlaygroundPage';
import { Qwen3Page } from './pages/Qwen3Page';

const PAGES: { id: PageId; label: string }[] = [
  { id: 'playground', label: 'Studio' },
  { id: 'interpret', label: 'Interpret' },
  { id: 'qwen3', label: 'Qwen3' },
  { id: 'performance', label: 'Performance' },
  { id: 'bench', label: 'Benchmarks' },
  { id: 'hardware', label: 'Hardware' },
  { id: 'arch', label: 'Architecture' },
  { id: 'models', label: 'Models' },
];

let booted = false;
async function boot(): Promise<void> {
  if (booted) return;
  booted = true;
  const params = new URLSearchParams(location.search);
  const prefer = params.get('backend') === 'cpu' ? 'cpu' : 'webgpu';
  manager.autotune = params.get('autotune') !== '0';
  try {
    const index = await fetchModelIndex();
    const def = index.find((m) => m.id === (params.get('model') ?? 'tiny-shakespeare')) ?? index[0];
    await manager.loadUrl(def.path, prefer);
  } catch (e) {
    console.error(e);
  }
}

export function App() {
  const read = () => {
    const h = location.hash.slice(1) as PageId;
    return PAGES.some((p) => p.id === h) ? h : 'playground';
  };
  const [page, setPage] = useState<PageId>(read);
  const s = useManager();
  useEffect(() => {
    void boot();
    const on = () => setPage(read());
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  const el = {
    playground: <PlaygroundPage />, interpret: <InterpretPage />, qwen3: <Qwen3Page />, performance: <PerformancePage />, bench: <BenchmarkPage />,
    hardware: <HardwarePage />, arch: <ArchitecturePage />, models: <ModelsPage />,
  }[page];
  return (
    <div className="app">
      <header className="topbar">
        <a className="brand" href="#playground" style={{ color: 'inherit', textDecoration: 'none' }}>
          <span className="mark">IRIS<i>·</i>GPT</span>
          <span className="tag">WebGPU transformer engine</span>
        </a>
        <nav className="tabs">
          {PAGES.map((p) => (
            <button key={p.id} className={`tab ${p.id === page ? 'active' : ''}`} onClick={() => navigate(p.id)} data-testid={`nav-${p.id}`}>
              {p.label}
            </button>
          ))}
        </nav>
        <div className="grow" />
        <a className="small muted" href="https://github.com/manuaishika/minigpt" target="_blank" rel="noreferrer">GitHub ↗</a>
        <BackendBadge />
      </header>
      <Telemetry />
      <main className="content">
        <div className="page" style={{ gap: 0 }}>
          {s.fallbackReason && (
            <div className="banner warn" style={{ marginBottom: 18 }} data-testid="fallback-banner">
              <b>CPU fallback active.</b> The model is running on the CPU (TypeScript reference engine), not the GPU. Reason: {s.fallbackReason}
            </div>
          )}
          {s.error && <div className="banner err" style={{ marginBottom: 18 }}>{s.error}</div>}
        </div>
        <ErrorBoundary resetKey={page}>{el}</ErrorBoundary>
      </main>
    </div>
  );
}
