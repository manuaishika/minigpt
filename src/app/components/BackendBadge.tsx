import { useManager } from '../hooks/store';

/** Always shows which backend is *actually* executing the model. */
export function BackendBadge() {
  const s = useManager();
  let cls = '';
  let text = 'NO ENGINE';
  if (s.status === 'initializing' || s.status === 'loading' || s.boot) text = 'BOOTING';
  else if (s.status === 'recovering') {
    cls = 'err';
    text = 'GPU LOST · RECOVERING';
  } else if (s.backend === 'webgpu') {
    cls = 'gpu';
    text = `WEBGPU · ${s.capability?.adapter?.vendor ?? ''} ${s.capability?.adapter?.architecture ?? ''}`.trim();
  } else if (s.backend === 'cpu') {
    cls = 'cpu';
    text = s.fallbackReason ? 'CPU FALLBACK' : 'CPU (selected)';
  }
  return (
    <span className={`badge ${cls}`} data-testid="backend-badge" data-backend={s.backend ?? 'none'} title={s.fallbackReason ?? s.engine?.description}>
      <span className="dot" />
      {text}
    </span>
  );
}
