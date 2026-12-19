import type { HealthResponse } from '../api/client';

interface Props {
  health: HealthResponse | null;
  busy: boolean;
  onPurge: () => void;
  onRefresh: () => void;
}

export function HardwareBar({ health, busy, onPurge, onRefresh }: Props) {
  const mem = health?.memory;
  const ceiling = health?.vram_ceiling_mb ?? 7372;
  const peak = mem?.vram_peak_mb ?? 0;
  const alloc = mem?.vram_allocated_mb ?? 0;
  const pct = Math.min(100, Math.round((Math.max(peak, alloc) / Math.max(1, ceiling)) * 100));

  return (
    <header className="hw-bar">
      <div className="hw-brand">
        <span>ACE-Step 1.5 Studio</span>
        <span className="hw-badge">React + Vite + FastAPI</span>
        <span className="hw-badge">FP8 W8A16 • &lt; 7.2 GB</span>
      </div>
      <div className="hw-metrics">
        <span>VRAM Alloc: <strong>{alloc.toFixed(1)} MB</strong></span>
        <span>Peak: <strong>{peak.toFixed(1)} / {ceiling.toFixed(0)} MB</strong></span>
        <div className="vram-bar-wrap" title={`${pct}% of ceiling`}>
          <div className="vram-bar-fill" style={{ width: `${pct}%` }} />
        </div>
        <span>RAM: <strong>{(mem?.ram_rss_mb ?? 0).toFixed(1)} MB</strong></span>
        <button onClick={onRefresh} disabled={busy}>Refresh</button>
        <button className="danger" onClick={onPurge} disabled={busy}>Purge VRAM/RAM</button>
      </div>
    </header>
  );
}
