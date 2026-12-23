import type { DitStepTelemetry, VaeChunkTelemetry } from '../api/client';

interface Props {
  ditSteps: DitStepTelemetry[];
  vaeChunks: VaeChunkTelemetry[];
  activeSolver: string;
  statusMsg: string;
  busy: boolean;
  shift?: number;
}

const W = 360;
const H = 112;
const PAD = { t: 12, r: 10, b: 20, l: 34 };
const PW = W - PAD.l - PAD.r;
const PH = H - PAD.t - PAD.b;

function toPath(points: Array<{ x: number; y: number }>): string {
  if (points.length === 0) return '';
  return points.map((p, i) => `${i === 0 ? 'M' : 'L'}${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' ');
}

function resolveActiveStageIdx(statusMsg: string, ditSteps: DitStepTelemetry[], vaeChunks: VaeChunkTelemetry[], busy: boolean): number {
  const m = (statusMsg || '').toLowerCase();
  if (m.includes('clap')) return 5;
  if (m.includes('demucs') || m.includes('master')) return 4;
  if (m.includes('pp-vae') || m.includes('stage 3b')) return 3;
  if (m.includes('stage 3') || m.includes('decode') || m.includes('vae') || vaeChunks.length > 0) {
    return busy ? 2 : 5;
  }
  if (m.includes('stage 2') || ditSteps.length > 0) return 1;
  return 0;
}

export function LiveTelemetryPanel({ ditSteps, vaeChunks, activeSolver, statusMsg, busy, shift = 3.0 }: Props) {
  if (!busy && ditSteps.length === 0 && vaeChunks.length === 0) {
    return null;
  }

  const lastDit = ditSteps[ditSteps.length - 1];
  const lastVae = vaeChunks[vaeChunks.length - 1];
  const totalSteps = lastDit?.total_steps || 23;
  const solverName = lastDit?.solver || activeSolver;
  const isHybrid = solverName.startsWith('yandika_cross_orde');
  const isSde = solverName === 'yandika_cross_orde_sde';

  // Reference shifted-linear Heun curve (for visual comparison against hybrid cosine curve)
  const refPts = Array.from({ length: totalSteps + 1 }, (_, i) => {
    const u = 1 - i / Math.max(1, totalSteps);
    const t = (shift * u) / (1 + (shift - 1) * u);
    return {
      x: PAD.l + (i / Math.max(1, totalSteps)) * PW,
      y: PAD.t + (1 - t) * PH,
    };
  });

  // Live schedule curve from emitted ODE steps
  const liveSchedPts = ditSteps.map((s) => ({
    x: PAD.l + ((s.step - 1) / Math.max(1, totalSteps)) * PW,
    y: PAD.t + (1 - Math.max(0, Math.min(1, s.t_curr))) * PH,
  }));
  const liveDot = liveSchedPts[liveSchedPts.length - 1];

  // g(t) SDE envelope overlay (scaled to chart height)
  const maxG = Math.max(0.001, ...ditSteps.map((s) => s.g_t), isSde ? 0.12 : 0.001);
  const gPts = ditSteps.map((s) => ({
    x: PAD.l + ((s.step - 1) / Math.max(1, totalSteps)) * PW,
    y: PAD.t + (1 - Math.min(1, s.g_t / maxG)) * PH,
  }));

  // Phase threshold y-line at t = 0.28 for hybrid solvers
  const pceY = PAD.t + (1 - 0.28) * PH;

  // Trajectory Dynamics: ||v_t|| and RMS(x_t)
  const vVals = ditSteps.map((s) => s.v_norm);
  const xVals = ditSteps.map((s) => s.x_rms);
  const vMin = Math.min(...vVals, 0);
  const vMax = Math.max(...vVals, vMin + 1e-4);
  const xMin = Math.min(...xVals, 0);
  const xMax = Math.max(...xVals, xMin + 1e-4);

  const vPts = ditSteps.map((s) => ({
    x: PAD.l + ((s.step - 1) / Math.max(1, totalSteps)) * PW,
    y: PAD.t + (1 - (s.v_norm - vMin) / (vMax - vMin)) * PH,
  }));
  const xPts = ditSteps.map((s) => ({
    x: PAD.l + ((s.step - 1) / Math.max(1, totalSteps)) * PW,
    y: PAD.t + (1 - (s.x_rms - xMin) / (xMax - xMin)) * PH,
  }));

  const stages = ['1A/1B LM+Cond', '2 DiT ODE', '3A VAE Decode', '3B PP-VAE', '3C Master', '4 CLAP'];
  const stageIdx = resolveActiveStageIdx(statusMsg, ditSteps, vaeChunks, busy);

  return (
    <div className="telemetry-panel">
      <div className="section-title" style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
        <span>Live Render Telemetry (~0 MB VRAM)</span>
        {lastDit && (
          <span className="telemetry-badge">
            {solverName} • {lastDit.phase} • Step {lastDit.step}/{totalSteps} • NFE {lastDit.nfe}
          </span>
        )}
      </div>

      <div className="stage-stepper">
        {stages.map((label, i) => (
          <div
            key={label}
            className={`stage-pill ${i < stageIdx ? 'done' : i === stageIdx ? (busy ? 'active' : 'done') : ''}`}
          >
            {label}
          </div>
        ))}
      </div>

      <div className="telemetry-grid">
        {/* Chart 1: Schedule & Solver Phase */}
        <div className="telemetry-card">
          <div className="telemetry-card-head">
            <span>Schedule &amp; Phase (t vs step)</span>
            <span className="telemetry-legend">
              <i className="dot-cyan" /> live t
              <i className="dot-muted" /> shift ref
              {isSde && (
                <>
                  <i className="dot-amber" /> g(t)
                </>
              )}
            </span>
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} className="telemetry-svg">
            {isHybrid && (
              <>
                <rect x={PAD.l} y={PAD.t} width={PW} height={Math.max(0, pceY - PAD.t)} fill="rgba(56, 189, 248, 0.08)" />
                <rect x={PAD.l} y={pceY} width={PW} height={Math.max(0, PAD.t + PH - pceY)} fill="rgba(34, 197, 94, 0.07)" />
                <line x1={PAD.l} y1={pceY} x2={PAD.l + PW} y2={pceY} stroke="#38bdf8" strokeDasharray="3 3" strokeOpacity={0.5} />
                <text x={PAD.l + 4} y={pceY - 3} fontSize="8" fill="#7dd3fc">PCE 3-NFE (t &gt; 0.28)</text>
                <text x={PAD.l + 4} y={pceY + 9} fontSize="8" fill="#86efac">Euler 1-NFE</text>
              </>
            )}
            <line x1={PAD.l} y1={PAD.t} x2={PAD.l} y2={PAD.t + PH} stroke="#283247" />
            <line x1={PAD.l} y1={PAD.t + PH} x2={PAD.l + PW} y2={PAD.t + PH} stroke="#283247" />
            <text x={4} y={PAD.t + 6} fontSize="8" fill="#94a3b8">1.0</text>
            <text x={4} y={PAD.t + PH} fontSize="8" fill="#94a3b8">0.0</text>
            <text x={PAD.l} y={H - 4} fontSize="8" fill="#94a3b8">0</text>
            <text x={PAD.l + PW - 16} y={H - 4} fontSize="8" fill="#94a3b8">{totalSteps}</text>

            <path d={toPath(refPts)} fill="none" stroke="#64748b" strokeWidth={1.2} strokeDasharray="4 3" />
            {isSde && gPts.length > 1 && (
              <path d={toPath(gPts)} fill="none" stroke="#f59e0b" strokeWidth={1.5} strokeDasharray="2 2" />
            )}
            {liveSchedPts.length > 1 && (
              <path d={toPath(liveSchedPts)} fill="none" stroke="#22d3ee" strokeWidth={2} />
            )}
            {liveDot && <circle cx={liveDot.x} cy={liveDot.y} r={3.5} fill="#22d3ee" stroke="#0b101a" strokeWidth={1.2} />}
          </svg>
        </div>

        {/* Chart 2: Trajectory Curvature / Dynamics */}
        <div className="telemetry-card">
          <div className="telemetry-card-head">
            <span>Trajectory Dynamics (‖v_t‖ &amp; RMS)</span>
            <span className="telemetry-legend">
              <i className="dot-purple" /> ‖v‖ {lastDit ? lastDit.v_norm.toFixed(1) : '--'}
              <i className="dot-green" /> rms {lastDit ? lastDit.x_rms.toFixed(2) : '--'}
            </span>
          </div>
          <svg viewBox={`0 0 ${W} ${H}`} className="telemetry-svg">
            <line x1={PAD.l} y1={PAD.t} x2={PAD.l} y2={PAD.t + PH} stroke="#283247" />
            <line x1={PAD.l} y1={PAD.t + PH} x2={PAD.l + PW} y2={PAD.t + PH} stroke="#283247" />
            <text x={2} y={PAD.t + 6} fontSize="7.5" fill="#94a3b8">{vMax.toFixed(0)}</text>
            <text x={2} y={PAD.t + PH} fontSize="7.5" fill="#94a3b8">{vMin.toFixed(0)}</text>
            <text x={PAD.l} y={H - 4} fontSize="8" fill="#94a3b8">Step 1</text>
            <text x={PAD.l + PW - 26} y={H - 4} fontSize="8" fill="#94a3b8">{totalSteps}</text>

            {vPts.length > 1 && <path d={toPath(vPts)} fill="none" stroke="#a78bfa" strokeWidth={1.8} />}
            {xPts.length > 1 && <path d={toPath(xPts)} fill="none" stroke="#34d399" strokeWidth={1.8} />}
          </svg>
        </div>
      </div>

      {/* Live VAE Decode Chunk Tracker */}
      {vaeChunks.length > 0 && (
        <div className="telemetry-card" style={{ marginTop: 8 }}>
          <div className="telemetry-card-head">
            <span>Live Stage 3A VAE Decode Chunks</span>
            <span className="telemetry-badge">
              {lastVae.chunk}/{lastVae.total_chunks} • {lastVae.chunk_sec.toFixed(2)}s • peak {lastVae.peak.toFixed(2)} • rms {lastVae.rms.toFixed(3)}
            </span>
          </div>
          <div className="vae-chunk-bars">
            {Array.from({ length: lastVae.total_chunks }, (_, idx) => {
              const ch = vaeChunks.find((c) => c.chunk === idx + 1);
              const pct = ch ? Math.min(100, Math.max(12, Math.round(ch.rms * 260))) : 8;
              return (
                <div
                  key={idx}
                  className={`vae-chunk-bar ${ch ? 'done' : ''}`}
                  style={{ height: `${pct}%` }}
                  title={ch ? `Chunk ${ch.chunk}: ${ch.chunk_sec.toFixed(2)}s | peak ${ch.peak.toFixed(2)} | rms ${ch.rms.toFixed(3)}` : `Chunk ${idx + 1} pending`}
                />
              );
            })}
          </div>
        </div>
      )}
    </div>
  );
}
