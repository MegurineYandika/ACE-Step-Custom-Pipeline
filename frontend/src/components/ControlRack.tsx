import type { GeneratePayload, HealthResponse } from '../api/client';

interface Props {
  health: HealthResponse | null;
  payload: GeneratePayload;
  onChange: (patch: Partial<GeneratePayload>) => void;
  onGenerate: () => void;
  busy: boolean;
}

export function ControlRack({ health, payload, onChange, onGenerate, busy }: Props) {
  const [cfgStart, cfgEnd] = (payload.cfg_interval || '0.0,0.92').split(',').map((v) => parseFloat(v) || 0);
  const setCfg = (s: number, e: number) => {
    const lo = Math.min(s, e).toFixed(2);
    const hi = Math.max(s, e).toFixed(2);
    onChange({ cfg_interval: `${lo},${hi}` });
  };

  return (
    <aside className="panel">
      <div className="section-card">
        <div className="section-title">Prompt &amp; Lyrics</div>
        <label className="field">
          Style Prompt
          <textarea
            value={payload.prompt_tags}
            onChange={(e) => onChange({ prompt_tags: e.target.value })}
            placeholder="Describe genre, instrumentation, tempo, mix..."
          />
        </label>
        <label className="check-row">
          <input
            type="checkbox"
            checked={payload.instrumental}
            onChange={(e) => onChange({ instrumental: e.target.checked })}
          />
          Instrumental Mode (canonical [Instrumental] + vocal suppression)
        </label>
        <label className="field">
          Lyrics {payload.instrumental ? '(ignored while Instrumental active)' : ''}
          <textarea
            value={payload.lyrics}
            disabled={payload.instrumental}
            onChange={(e) => onChange({ lyrics: e.target.value })}
            placeholder="[verse] ... [chorus] ..."
          />
        </label>
        <label className="check-row">
          <input
            type="checkbox"
            checked={payload.auto_hiragana}
            onChange={(e) => onChange({ auto_hiragana: e.target.checked })}
          />
          Auto-Hiragana (JP, CPU 0 MB VRAM)
        </label>
      </div>

      <div className="section-card">
        <div className="section-title">Models &amp; Precision</div>
        <div className="field-row">
          <label className="field">
            DiT Backbone
            <select
              value={payload.dit_variant}
              onChange={(e) => onChange({ dit_variant: e.target.value })}
            >
              {(health?.dit_variants ?? ['acestep-v15-xl-sft', 'acestep-v15-sft']).map((v) => (
                <option key={v} value={v}>{v}</option>
              ))}
            </select>
          </label>
          <label className="field">
            DiT Render Mode
            <select
              value={payload.dit_render_mode}
              onChange={(e) => onChange({ dit_render_mode: e.target.value })}
            >
              {(health?.dit_render_modes ?? ['auto', 'fp8', 'int8', 'bf16', 'nf4']).map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </label>
        </div>
        <div className="field-row">
          <label className="field">
            5Hz LM Planner
            <select
              value={payload.lm_variant}
              onChange={(e) => onChange({ lm_variant: e.target.value })}
            >
              {(health?.lm_variants ?? ['acestep-5Hz-lm-4B', 'acestep-5Hz-lm-1.7B', 'acestep-5Hz-lm-0.6B']).map((v) => (
                <option key={v} value={v}>{v}</option>
              ))}
            </select>
          </label>
          <label className="field">
            LM Render Mode
            <select
              value={payload.lm_render_mode}
              onChange={(e) => onChange({ lm_render_mode: e.target.value })}
            >
              {(health?.lm_render_modes ?? ['auto', 'fp8', 'bf16', '4bit_nf4']).map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </label>
        </div>
      </div>

      <div className="section-card">
        <div className="section-title">Stage 3A VAE Decoder &amp; Stage 3B PP-VAE</div>
        <label className="field">
          Stage 3A VAE Decoder (Drop-in FP32)
          <select
            value={payload.vae_variant}
            onChange={(e) => onChange({ vae_variant: e.target.value })}
          >
            {(health?.vae_variants ?? [
              { id: 'default', label: 'Default Oobleck VAE (Safetensors)' },
              { id: 'scragvae', label: 'ScragVAE (Safetensors)' },
              { id: 'scragvae_gguf', label: 'ScragVAE (GGUF BF16)' },
            ]).map((v) => (
              <option key={v.id} value={v.id}>{v.label}</option>
            ))}
          </select>
        </label>
        <label className="field">
          Custom VAE Path (optional .gguf / dir)
          <input
            type="text"
            value={payload.vae_custom_path ?? ''}
            onChange={(e) => onChange({ vae_custom_path: e.target.value || null })}
            placeholder="Leave blank for selected preset"
          />
        </label>
        <label className="field">
          Stage 3B Post-Process VAE (HOT-Step-PP-VAE)
          <select
            value={payload.pp_vae_variant}
            onChange={(e) => onChange({ pp_vae_variant: e.target.value })}
          >
            {(health?.pp_vae_variants ?? [
              { id: 'none', label: 'Off (Bypass)' },
              { id: 'hotstep_pp_vae_f32', label: 'HOT-Step-PP-VAE (GGUF F32)' },
              { id: 'hotstep_pp_vae_f16', label: 'HOT-Step-PP-VAE (GGUF F16)' },
              { id: 'safetensors', label: 'Custom Local (.safetensors)' },
            ]).map((v) => (
              <option key={v.id} value={v.id}>{v.label}</option>
            ))}
          </select>
        </label>
        <label className="field">
          PP-VAE Dry/Wet Mix: {payload.pp_vae_mix.toFixed(2)}
          <input
            type="range"
            min={0}
            max={1}
            step={0.05}
            value={payload.pp_vae_mix}
            disabled={payload.pp_vae_variant === 'none'}
            onChange={(e) => onChange({ pp_vae_mix: parseFloat(e.target.value) })}
          />
        </label>
      </div>

      <div className="section-card">
        <div className="section-title">Solver &amp; Calibrated Controls</div>
        <div className="field-row">
          <label className="field">
            ODE Solver
            <select
              value={payload.solver_name}
              onChange={(e) => onChange({ solver_name: e.target.value })}
            >
              {(health?.solvers ?? [{ id: 'heun', name: 'Heun (Order 2)', order: 2 }]).map((s) => (
                <option key={s.id} value={s.id}>{s.name}</option>
              ))}
            </select>
          </label>
          <label className="field">
            Steps: {payload.num_inference_steps}
            <input
              type="range"
              min={4}
              max={64}
              step={1}
              value={payload.num_inference_steps}
              onChange={(e) => onChange({ num_inference_steps: parseInt(e.target.value, 10) })}
            />
          </label>
        </div>
        <div className="field-row">
          <label className="field">
            Duration (s): {payload.duration_seconds}
            <input
              type="range"
              min={10}
              max={360}
              step={5}
              value={payload.duration_seconds}
              onChange={(e) => onChange({ duration_seconds: parseFloat(e.target.value) })}
            />
          </label>
          <label className="field">
            Seed
            <input
              type="number"
              value={payload.seed}
              onChange={(e) => onChange({ seed: parseInt(e.target.value, 10) || 42 })}
            />
          </label>
        </div>
        <div className="field-row">
          <label className="field">
            5Hz-LM Rep Penalty: {payload.lm_repetition_penalty.toFixed(2)}
            <input
              type="range"
              min={1.0}
              max={1.35}
              step={0.01}
              value={payload.lm_repetition_penalty}
              onChange={(e) => onChange({ lm_repetition_penalty: parseFloat(e.target.value) })}
            />
          </label>
          <label className="field">
            TeaCache Thresh: {payload.teacache_thresh.toFixed(2)}
            <input
              type="range"
              min={0.0}
              max={0.3}
              step={0.01}
              value={payload.teacache_thresh}
              onChange={(e) => onChange({ teacache_thresh: parseFloat(e.target.value) })}
            />
          </label>
        </div>
        <div className="field-row">
          <label className="field">
            CFG Start: {cfgStart.toFixed(2)}
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={cfgStart}
              onChange={(e) => setCfg(parseFloat(e.target.value), cfgEnd)}
            />
          </label>
          <label className="field">
            CFG End: {cfgEnd.toFixed(2)}
            <input
              type="range"
              min={0}
              max={1}
              step={0.01}
              value={cfgEnd}
              onChange={(e) => setCfg(cfgStart, parseFloat(e.target.value))}
            />
          </label>
        </div>
        <div className="field-row">
          <label className="field">
            Guidance: {payload.guidance_scale.toFixed(1)}
            <input
              type="range"
              min={1}
              max={15}
              step={0.1}
              value={payload.guidance_scale}
              onChange={(e) => onChange({ guidance_scale: parseFloat(e.target.value) })}
            />
          </label>
          <label className="field">
            Mastering Profile
            <select
              value={payload.master_profile}
              onChange={(e) => onChange({ master_profile: e.target.value })}
            >
              {(health?.master_profiles ?? ['clean_air', 'rock_warmth', 'none']).map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </label>
        </div>
        <label className="check-row">
          <input
            type="checkbox"
            checked={payload.auto_adaptive}
            onChange={(e) => onChange({ auto_adaptive: e.target.checked })}
          />
          Auto-Adaptive Controller (CP1/CP2/CP3)
        </label>
        <label className="check-row">
          <input
            type="checkbox"
            checked={payload.separate_stems}
            onChange={(e) => onChange({ separate_stems: e.target.checked })}
          />
          Separate 6 Stems (htdemucs_6s)
        </label>
        <label className="check-row">
          <input
            type="checkbox"
            checked={payload.compute_clap}
            onChange={(e) => onChange({ compute_clap: e.target.checked, eval_dual_clap: e.target.checked })}
          />
          Evaluate Dual-CLAP Score
        </label>
      </div>

      <button className="primary" onClick={onGenerate} disabled={busy}>
        {busy ? 'Synthesizing...' : 'Synthesize Audio'}
      </button>
    </aside>
  );
}
