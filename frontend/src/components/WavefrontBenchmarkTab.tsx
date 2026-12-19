import { useState } from 'react';
import type { GeneratePayload, HealthResponse } from '../api/client';

interface Props {
  health: HealthResponse | null;
  basePayload: GeneratePayload;
  rows: Record<string, any>[];
  busy: boolean;
  onRunBatch: (cfg: Record<string, any>) => void;
  onRefreshBenchmarks: () => void;
}

export function WavefrontBenchmarkTab({
  health,
  basePayload,
  rows,
  busy,
  onRunBatch,
  onRefreshBenchmarks,
}: Props) {
  const [selectedSolvers, setSelectedSolvers] = useState<string[]>(['euler', 'heun', 'ab3']);
  const [budgetMode, setBudgetMode] = useState<'equal_nfe' | 'equal_steps'>('equal_nfe');
  const [sharedSteps, setSharedSteps] = useState<number>(24);
  const [nfeBudget, setNfeBudget] = useState<number>(47);
  const [resumeBatchId, setResumeBatchId] = useState<string>('');

  const toggleSolver = (id: string) => {
    setSelectedSolvers((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  };

  return (
    <div>
      <div className="section-card">
        <div className="section-title">Stage-Coalesced Wavefront Benchmark</div>
        <div style={{ color: 'var(--muted)', marginBottom: 6 }}>
          Select solvers to sweep under shared conditioning &amp; seed ({basePayload.seed}) with 1x model load per stage:
        </div>
        <div className="chip-list">
          {(health?.solvers ?? [
            { id: 'euler', name: 'Euler (O1)', order: 1 },
            { id: 'heun', name: 'Heun (O2)', order: 2 },
            { id: 'ab3', name: 'AB3 (O3)', order: 3 },
          ]).map((s) => (
            <button
              key={s.id}
              type="button"
              className={`chip ${selectedSolvers.includes(s.id) ? 'selected' : ''}`}
              onClick={() => toggleSolver(s.id)}
            >
              O{s.order} • {s.id}
            </button>
          ))}
        </div>

        <div className="field-row" style={{ marginTop: 8 }}>
          <label className="field">
            Budget Mode
            <select value={budgetMode} onChange={(e) => setBudgetMode(e.target.value as any)}>
              <option value="equal_nfe">Equal-NFE (Iso-Compute)</option>
              <option value="equal_steps">Equal-Steps (Same N)</option>
            </select>
          </label>
          {budgetMode === 'equal_nfe' ? (
            <label className="field">
              Target NFE Budget: {nfeBudget}
              <input
                type="number"
                value={nfeBudget}
                min={8}
                max={120}
                onChange={(e) => setNfeBudget(parseInt(e.target.value, 10) || 47)}
              />
            </label>
          ) : (
            <label className="field">
              Shared Steps: {sharedSteps}
              <input
                type="number"
                value={sharedSteps}
                min={4}
                max={80}
                onChange={(e) => setSharedSteps(parseInt(e.target.value, 10) || 24)}
              />
            </label>
          )}
        </div>

        <label className="field">
          Resume Batch ID (Optional)
          <input
            type="text"
            value={resumeBatchId}
            onChange={(e) => setResumeBatchId(e.target.value)}
            placeholder="Leave blank for new batch"
          />
        </label>

        <div style={{ display: 'flex', gap: 8 }}>
          <button
            className="primary"
            disabled={busy || selectedSolvers.length === 0}
            onClick={() =>
              onRunBatch({
                prompt_tags: basePayload.prompt_tags,
                lyrics: basePayload.lyrics,
                solvers: selectedSolvers,
                budget_mode: budgetMode,
                shared_steps: sharedSteps,
                target_nfe_budget: nfeBudget,
                duration_seconds: basePayload.duration_seconds,
                seed: basePayload.seed,
                dit_variant: basePayload.dit_variant,
                dit_render_mode: basePayload.dit_render_mode,
                lm_variant: basePayload.lm_variant,
                lm_render_mode: basePayload.lm_render_mode,
                lm_best_of_n: basePayload.lm_best_of_n,
                vae_variant: basePayload.vae_variant,
                vae_custom_path: basePayload.vae_custom_path,
                pp_vae_variant: basePayload.pp_vae_variant,
                pp_vae_mix: basePayload.pp_vae_mix,
                master_profile: basePayload.master_profile,
                instrumental: basePayload.instrumental,
                auto_adaptive: basePayload.auto_adaptive,
                eval_clap: true,
                eval_dual_clap: true,
                resume_batch_id: resumeBatchId.trim() || null,
              })
            }
          >
            Run Wavefront Benchmark ({selectedSolvers.length} solvers)
          </button>
          <button type="button" onClick={onRefreshBenchmarks} disabled={busy}>
            Refresh Logs
          </button>
        </div>
      </div>

      <div className="section-card">
        <div className="section-title">Experiment Telemetry Logs ({rows.length})</div>
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Run ID</th>
                <th>LM</th>
                <th>DiT</th>
                <th>Solver</th>
                <th>Steps</th>
                <th>Dur (s)</th>
                <th>Total (s)</th>
                <th>Peak VRAM</th>
                <th>CLAP</th>
                <th>HF &gt;4k%</th>
                <th>Rolloff</th>
              </tr>
            </thead>
            <tbody>
              {rows.slice(0, 25).map((r, i) => (
                <tr key={r.run_id ?? i}>
                  <td>{r.run_id ?? '—'}</td>
                  <td>{r.lm_precision ?? '—'}</td>
                  <td>{r.dit_precision ?? r.dit_render_mode ?? '—'}</td>
                  <td>{r.solver_name}</td>
                  <td>{r.steps ?? r.scheduler_steps}</td>
                  <td>{r.duration_seconds}</td>
                  <td>{Number(r.total_time_sec ?? r.wall_clock_sec ?? 0).toFixed(1)}</td>
                  <td>{Number(r.global_peak_vram_mb ?? r.peak_vram_mb ?? 0).toFixed(0)} MB</td>
                  <td>{r.clap_score != null ? Number(r.clap_score).toFixed(3) : '—'}</td>
                  <td>
                    {r.high_freq_energy_ratio != null
                      ? `${(Number(r.high_freq_energy_ratio) * 100).toFixed(2)}%`
                      : '—'}
                  </td>
                  <td>{r.spectral_rolloff != null ? `${Number(r.spectral_rolloff).toFixed(0)} Hz` : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
