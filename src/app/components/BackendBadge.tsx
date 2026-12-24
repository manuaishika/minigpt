import { useManager } from '../hooks/store';

/** Always shows which backend is *actually* executing the model. */
export function BackendBadge() {
  const s = useManager();
  let cls = '';
  let text = 'NO ENGINE';
  let short = 'NONE';
  if (s.status === 'initializing' || s.status === 'loading' || s.boot) text = short = 'BOOTING';
  else if (s.status === 'recovering') {
    cls = 'err';
    text = 'GPU LOST · RECOVERING';
    short = 'GPU LOST';
  } else if (s.backend === 'webgpu') {
    cls = 'gpu';
    text = `WEBGPU · ${s.capability?.adapter?.vendor ?? ''} ${s.capability?.adapter?.architecture ?? ''}`.trim();
    short = 'WEBGPU';
  } else if (s.backend === 'cpu') {
    cls = 'cpu';
    text = s.fallbackReason ? 'CPU FALLBACK' : 'CPU (selected)';
    short = s.fallbackReason ? 'CPU FALLBACK' : 'CPU';
  }
  return (
    <span className={`badge ${cls}`} data-testid="backend-badge" data-backend={s.backend ?? 'none'} title={s.fallbackReason ?? s.engine?.description}>
      <span className="dot" />
      <span className="long">{text}</span>
      <span className="short" aria-hidden>{short}</span>
    </span>
  );
}
