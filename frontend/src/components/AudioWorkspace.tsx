import type { DitStepTelemetry, OutputFileItem, VaeChunkTelemetry } from '../api/client';
import { LiveTelemetryPanel } from './LiveTelemetryPanel';

interface Props {
  result: any | null;
  statusMsg: string;
  progress: number;
  error: string | null;
  outputs: OutputFileItem[];
  onSelectForStems: (path: string) => void;
  ditSteps: DitStepTelemetry[];
  vaeChunks: VaeChunkTelemetry[];
  activeSolver: string;
  busy: boolean;
  shift?: number;
}

export function AudioWorkspace({
  result,
  statusMsg,
  progress,
  error,
  outputs,
  onSelectForStems,
  ditSteps,
  vaeChunks,
  activeSolver,
  busy,
  shift = 3.0,
}: Props) {
  const rec = result?.record;
  const audioUrl: string | null = result?.audio_url ?? null;

  return (
    <div>
      {error && (
        <div className="status-box err">
          <strong>Error:</strong> {error}
        </div>
      )}
      <div className={`status-box ${result && !error ? 'ok' : ''}`}>
        <div>{statusMsg || 'Ready — configure prompt, precision & VAE in the left rack.'}</div>
        {progress > 0 && progress < 1 && (
          <div className="progress-track">
            <div className="progress-fill" style={{ width: `${Math.round(progress * 100)}%` }} />
          </div>
        )}
      </div>

      <LiveTelemetryPanel
        ditSteps={ditSteps}
        vaeChunks={vaeChunks}
        activeSolver={activeSolver}
        statusMsg={statusMsg}
        busy={busy}
        shift={shift}
      />

      <div className="section-card">
        <div className="section-title">Master Output</div>
        {audioUrl ? (
          <>
            <audio controls src={audioUrl} />
            <div style={{ display: 'flex', gap: 8, marginTop: 8, flexWrap: 'wrap' }}>
              <a href={audioUrl} download>
                <button type="button">Download WAV</button>
              </a>
              <button type="button" onClick={() => onSelectForStems(result.audio_path)}>
                Send to 6-Stem Deck
              </button>
            </div>
          </>
        ) : (
          <div style={{ color: 'var(--muted)' }}>No track generated in this session yet.</div>
        )}
      </div>

      {rec && (
        <div className="kpi-grid">
          <div className="kpi-card">
            <div className="kpi-label">Total Time (RTF)</div>
            <div className="kpi-val">{Number(rec.wall_clock_sec ?? 0).toFixed(1)}s</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Peak VRAM</div>
            <div className="kpi-val">{Number(rec.peak_vram_mb ?? 0).toFixed(0)} MB</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">CLAP Score</div>
            <div className="kpi-val">{rec.clap_score != null ? Number(rec.clap_score).toFixed(3) : '—'}</div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">HF &gt; 4 kHz</div>
            <div className="kpi-val">
              {rec.high_freq_energy_ratio != null ? `${(Number(rec.high_freq_energy_ratio) * 100).toFixed(2)}%` : '—'}
            </div>
          </div>
          <div className="kpi-card">
            <div className="kpi-label">Rolloff 85%</div>
            <div className="kpi-val">{rec.spectral_rolloff != null ? `${Number(rec.spectral_rolloff).toFixed(0)} Hz` : '—'}</div>
          </div>
        </div>
      )}

      <div className="section-card">
        <div className="section-title">Recent Outputs ({outputs.length})</div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>File</th>
                <th>Size</th>
                <th>Play</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {outputs.slice(0, 12).map((f) => (
                <tr key={f.path}>
                  <td title={f.path}>{f.name}</td>
                  <td>{f.size_mb.toFixed(1)} MB</td>
                  <td style={{ minWidth: 210 }}>
                    <audio controls preload="none" src={f.url} />
                  </td>
                  <td>
                    <button type="button" onClick={() => onSelectForStems(f.path)}>
                      6-Stem
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
