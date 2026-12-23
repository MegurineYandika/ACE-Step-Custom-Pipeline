export interface MemorySnapshot {
  tag: string;
  ram_rss_mb: number;
  ram_vms_mb: number;
  vram_allocated_mb: number;
  vram_reserved_mb: number;
  vram_peak_mb: number;
}

export interface VariantOption {
  id: string;
  label: string;
  repo?: string;
}

export interface SolverOption {
  id: string;
  name: string;
  order: number;
  group?: string;
  nfe_label?: string;
  description?: string;
  latex_formula?: string;
}

export interface HealthResponse {
  status: string;
  memory: MemorySnapshot;
  vram_ceiling_mb: number;
  dit_variants: string[];
  dit_render_modes: string[];
  lm_variants: string[];
  lm_render_modes: string[];
  vae_variants: VariantOption[];
  pp_vae_variants: VariantOption[];
  solvers: SolverOption[];
  master_profiles: string[];
  remix_modes: string[];
  cache_status: Record<string, boolean>;
  queue_depth: number;
}

export interface GeneratePayload {
  prompt_tags: string;
  lyrics: string;
  duration_seconds: number;
  solver_name: string;
  solver_eta: number;
  num_inference_steps: number;
  guidance_scale: number;
  timestep_shift: number;
  seed: number;
  dit_variant: string;
  dit_render_mode: string;
  lm_variant: string;
  lm_render_mode: string;
  lm_best_of_n: number;
  lm_repetition_penalty: number;
  teacache_thresh: number;
  cfg_interval: string;
  use_lm_planner: boolean;
  compute_clap: boolean;
  eval_dual_clap: boolean;
  refine: boolean;
  refine_denoise: number;
  instrumental: boolean;
  auto_hiragana: boolean;
  vae_variant: string;
  vae_custom_path?: string | null;
  pp_vae_variant: string;
  pp_vae_mix: number;
  mix_polish: boolean;
  master_profile: string;
  separate_stems: boolean;
  auto_adaptive: boolean;
  remix_mode: string;
  remix_strength: number;
}

export interface OutputFileItem {
  name: string;
  path: string;
  url: string;
  size_mb: number;
  mtime: number;
}

export interface DitStepTelemetry {
  stage: 'dit_step';
  solver: string;
  step: number;
  total_steps: number;
  t_curr: number;
  t_next: number;
  nfe: number;
  phase: string;
  g_t: number;
  v_norm: number;
  x_rms: number;
}

export interface VaeChunkTelemetry {
  stage: 'vae_decode';
  chunk: number;
  total_chunks: number;
  chunk_sec: number;
  peak: number;
  rms: number;
}

export interface JobEvent {
  type: 'progress' | 'log' | 'telemetry' | 'done' | 'error';
  ts: number;
  message?: string;
  progress?: number;
  result?: any;
  error?: string;
  // Telemetry payload fields (flattened by server)
  stage?: 'dit_step' | 'vae_decode' | string;
  solver?: string;
  step?: number;
  total_steps?: number;
  t_curr?: number;
  t_next?: number;
  nfe?: number;
  phase?: string;
  g_t?: number;
  v_norm?: number;
  x_rms?: number;
  chunk?: number;
  total_chunks?: number;
  chunk_sec?: number;
  peak?: number;
  rms?: number;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch('/api/health');
  if (!res.ok) throw new Error(`Health failed (${res.status})`);
  return res.json();
}

export async function triggerPurge(): Promise<{ before: MemorySnapshot; after: MemorySnapshot }> {
  const res = await fetch('/api/purge', { method: 'POST' });
  if (!res.ok) throw new Error(`Purge failed (${res.status})`);
  return res.json();
}

export async function submitGenerate(payload: GeneratePayload): Promise<{ job_id: string }> {
  const res = await fetch('/api/generate', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Generate failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function submitWavefrontBenchmark(payload: Record<string, any>): Promise<{ job_id: string }> {
  const res = await fetch('/api/benchmark/wavefront', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(`Wavefront failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function submitStemSplit(audio_path: string): Promise<{ job_id: string }> {
  const res = await fetch('/api/stems/split', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ audio_path }),
  });
  if (!res.ok) throw new Error(`Stem split failed (${res.status}): ${await res.text()}`);
  return res.json();
}

export async function fetchOutputs(): Promise<{ files: OutputFileItem[] }> {
  const res = await fetch('/api/outputs');
  if (!res.ok) throw new Error(`Outputs failed (${res.status})`);
  return res.json();
}

export async function fetchBenchmarks(): Promise<{
  experiment_logs: Record<string, any>[];
  thesis_experiments: Record<string, any>[];
}> {
  const res = await fetch('/api/benchmarks');
  if (!res.ok) throw new Error(`Benchmarks failed (${res.status})`);
  return res.json();
}

export function subscribeJobEvents(
  jobId: string,
  onEvent: (evt: JobEvent) => void,
  onStreamError?: () => void
): EventSource {
  const es = new EventSource(`/api/jobs/${jobId}/events`);
  es.onmessage = (msg) => {
    try {
      const evt: JobEvent = JSON.parse(msg.data);
      onEvent(evt);
      if (evt.type === 'done' || evt.type === 'error') {
        es.close();
      }
    } catch {
      // ignore malformed event
    }
  };
  es.onerror = () => {
    es.close();
    if (onStreamError) onStreamError();
  };
  return es;
}
