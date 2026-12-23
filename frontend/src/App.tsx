import { useCallback, useEffect, useState } from 'react';
import {
  fetchBenchmarks,
  fetchHealth,
  fetchOutputs,
  submitGenerate,
  submitStemSplit,
  submitWavefrontBenchmark,
  subscribeJobEvents,
  triggerPurge,
  type DitStepTelemetry,
  type GeneratePayload,
  type HealthResponse,
  type OutputFileItem,
  type VaeChunkTelemetry,
} from './api/client';
import { AudioWorkspace } from './components/AudioWorkspace';
import { ControlRack } from './components/ControlRack';
import { HardwareBar } from './components/HardwareBar';
import { StemDeck } from './components/StemDeck';
import { WavefrontBenchmarkTab } from './components/WavefrontBenchmarkTab';

const DEFAULT_PAYLOAD: GeneratePayload = {
  prompt_tags: 'Modern progressive metal and djent instrumental, 130 BPM, high-gain guitars, punchy acoustic drums, instrumental',
  lyrics: '',
  duration_seconds: 30,
  solver_name: 'heun',
  solver_eta: 0.1,
  num_inference_steps: 32,
  guidance_scale: 4.3,
  timestep_shift: 3.0,
  seed: 304,
  dit_variant: 'acestep-v15-xl-sft',
  dit_render_mode: 'auto',
  lm_variant: 'acestep-5Hz-lm-4B',
  lm_render_mode: 'auto',
  lm_best_of_n: 1,
  lm_repetition_penalty: 1.12,
  teacache_thresh: 0.08,
  cfg_interval: '0.00,0.92',
  use_lm_planner: true,
  compute_clap: true,
  eval_dual_clap: true,
  refine: false,
  refine_denoise: 0.2,
  instrumental: true,
  auto_hiragana: true,
  vae_variant: 'default',
  vae_custom_path: null,
  pp_vae_variant: 'none',
  pp_vae_mix: 1.0,
  mix_polish: false,
  master_profile: 'clean_air',
  separate_stems: false,
  auto_adaptive: true,
  remix_mode: 'Style Cover (Full Steps, No Stutter)',
  remix_strength: 0.85,
};

export function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [payload, setPayload] = useState<GeneratePayload>(DEFAULT_PAYLOAD);
  const [tab, setTab] = useState<'studio' | 'benchmark' | 'stems'>('studio');
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState('Connecting to FastAPI backend...');
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<any | null>(null);
  const [outputs, setOutputs] = useState<OutputFileItem[]>([]);
  const [benchRows, setBenchRows] = useState<Record<string, any>[]>([]);
  const [stemPath, setStemPath] = useState('');
  const [stemUrls, setStemUrls] = useState<Record<string, string>>({});
  const [stemZipUrl, setStemZipUrl] = useState<string | null>(null);
  const [ditSteps, setDitSteps] = useState<DitStepTelemetry[]>([]);
  const [vaeChunks, setVaeChunks] = useState<VaeChunkTelemetry[]>([]);

  const refreshAll = useCallback(async () => {
    try {
      const [h, o, b] = await Promise.all([fetchHealth(), fetchOutputs(), fetchBenchmarks()]);
      setHealth(h);
      setOutputs(o.files);
      setBenchRows(b.experiment_logs);
      setStatusMsg('Connected • GPU worker ready.');
      setError(null);
    } catch (err: any) {
      setError(err?.message ?? 'Failed to reach FastAPI server');
    }
  }, []);

  useEffect(() => {
    refreshAll();
  }, [refreshAll]);

  const handlePurge = async () => {
    setBusy(true);
    try {
      const res = await triggerPurge();
      setStatusMsg(
        `Purged VRAM: ${res.before.vram_allocated_mb.toFixed(1)} -> ${res.after.vram_allocated_mb.toFixed(1)} MB • RAM: ${res.after.ram_rss_mb.toFixed(1)} MB`
      );
      await refreshAll();
    } catch (err: any) {
      setError(err?.message ?? 'Purge failed');
    } finally {
      setBusy(false);
    }
  };

  const trackJob = (jobId: string, onDone: (res: any) => void) => {
    subscribeJobEvents(
      jobId,
      (evt) => {
        if (evt.type === 'progress') {
          setStatusMsg(evt.message ?? 'Running...');
          setProgress(evt.progress ?? 0);
        } else if (evt.type === 'telemetry') {
          if (evt.stage === 'dit_step' && evt.step != null) {
            setDitSteps((prev) => {
              const nextItem: DitStepTelemetry = {
                stage: 'dit_step',
                solver: evt.solver || 'heun',
                step: evt.step!,
                total_steps: evt.total_steps || 1,
                t_curr: evt.t_curr ?? 0,
                t_next: evt.t_next ?? 0,
                nfe: evt.nfe ?? 0,
                phase: evt.phase || 'O2',
                g_t: evt.g_t ?? 0,
                v_norm: evt.v_norm ?? 0,
                x_rms: evt.x_rms ?? 0,
              };
              const idx = prev.findIndex((p) => p.step === nextItem.step);
              if (idx >= 0) {
                const cp = prev.slice();
                cp[idx] = nextItem;
                return cp;
              }
              return [...prev, nextItem];
            });
          } else if (evt.stage === 'vae_decode' && evt.chunk != null) {
            setVaeChunks((prev) => {
              const nextChunk: VaeChunkTelemetry = {
                stage: 'vae_decode',
                chunk: evt.chunk!,
                total_chunks: evt.total_chunks || 1,
                chunk_sec: evt.chunk_sec ?? 0,
                peak: evt.peak ?? 0,
                rms: evt.rms ?? 0,
              };
              const idx = prev.findIndex((c) => c.chunk === nextChunk.chunk);
              if (idx >= 0) {
                const cp = prev.slice();
                cp[idx] = nextChunk;
                return cp;
              }
              return [...prev, nextChunk];
            });
          }
        } else if (evt.type === 'done') {
          setProgress(1);
          setStatusMsg('Completed.');
          setBusy(false);
          onDone(evt.result);
          refreshAll();
        } else if (evt.type === 'error') {
          setError(evt.error ?? 'Job failed');
          setBusy(false);
        }
      },
      () => {
        setBusy(false);
      }
    );
  };

  const handleGenerate = async () => {
    setBusy(true);
    setError(null);
    setProgress(0.02);
    setDitSteps([]);
    setVaeChunks([]);
    setStatusMsg('Submitting synthesis job...');
    try {
      const { job_id } = await submitGenerate(payload);
      trackJob(job_id, (res) => {
        setResult(res);
        if (res?.audio_path) setStemPath(res.audio_path);
        if (res?.stems && Object.keys(res.stems).length > 0) {
          setStemUrls(res.stems);
          setStemZipUrl(res.stems_zip_url ?? null);
        }
      });
    } catch (err: any) {
      setError(err?.message ?? 'Submit failed');
      setBusy(false);
    }
  };

  const handleWavefrontBatch = async (cfg: Record<string, any>) => {
    setBusy(true);
    setError(null);
    setProgress(0.02);
    setStatusMsg('Launching Wavefront batch...');
    try {
      const { job_id } = await submitWavefrontBenchmark(cfg);
      trackJob(job_id, (res) => {
        setStatusMsg(
          `Wavefront Complete [${res.batch_id}] • ${res.total_model_loads} loads (saved ~${res.estimated_loads_saved})`
        );
      });
    } catch (err: any) {
      setError(err?.message ?? 'Batch failed');
      setBusy(false);
    }
  };

  const handleSplitStems = async () => {
    setBusy(true);
    setError(null);
    setProgress(0.05);
    setStatusMsg('Running htdemucs_6s 6-stem separation...');
    try {
      const { job_id } = await submitStemSplit(stemPath);
      trackJob(job_id, (res) => {
        setStemUrls(res.stems ?? {});
        setStemZipUrl(res.zip_url ?? null);
        setStatusMsg(`6-Stem Split Complete (${res.wall_clock_sec}s, Peak ${res.peak_vram_mb} MB)`);
      });
    } catch (err: any) {
      setError(err?.message ?? 'Stem split failed');
      setBusy(false);
    }
  };

  return (
    <div className="app-shell">
      <HardwareBar health={health} busy={busy} onPurge={handlePurge} onRefresh={refreshAll} />
      <main className="studio-grid">
        <ControlRack
          health={health}
          payload={payload}
          onChange={(patch) => setPayload((prev) => ({ ...prev, ...patch }))}
          onGenerate={handleGenerate}
          busy={busy}
        />
        <section className="panel">
          <nav className="tabs">
            <button className={`tab-btn ${tab === 'studio' ? 'active' : ''}`} onClick={() => setTab('studio')}>
              Synthesis Studio
            </button>
            <button className={`tab-btn ${tab === 'benchmark' ? 'active' : ''}`} onClick={() => setTab('benchmark')}>
              Wavefront Benchmark
            </button>
            <button className={`tab-btn ${tab === 'stems' ? 'active' : ''}`} onClick={() => setTab('stems')}>
              6-Stem Deck
            </button>
          </nav>

          {tab === 'studio' && (
            <AudioWorkspace
              result={result}
              statusMsg={statusMsg}
              progress={progress}
              error={error}
              outputs={outputs}
              onSelectForStems={(p) => {
                setStemPath(p);
                setTab('stems');
              }}
              ditSteps={ditSteps}
              vaeChunks={vaeChunks}
              activeSolver={payload.solver_name}
              busy={busy}
              shift={payload.timestep_shift}
            />
          )}
          {tab === 'benchmark' && (
            <WavefrontBenchmarkTab
              health={health}
              basePayload={payload}
              rows={benchRows}
              busy={busy}
              onRunBatch={handleWavefrontBatch}
              onRefreshBenchmarks={refreshAll}
            />
          )}
          {tab === 'stems' && (
            <StemDeck
              audioPath={stemPath}
              onChangePath={setStemPath}
              stemUrls={stemUrls}
              zipUrl={stemZipUrl}
              busy={busy}
              onSplit={handleSplitStems}
            />
          )}
        </section>
      </main>
    </div>
  );
}
export default App;
