// frontend/src/App.tsx
import React, { useState, useMemo, useEffect, useCallback } from 'react';
import {
  Layers,
  Shuffle,
  Upload,
  ArrowLeftRight,
  Eye,
  Sliders,
  Play,
  Server,
  Grid,
  CheckCircle2,
  AlertCircle,
  Bot,
} from 'lucide-react';
import {
  MODELS,
  CGAN_CLASSES,
  XAI_METHODS,
  type ModelFamily,
  type XaiMethodId,
} from './modelConfig';
import AgentTab from './AgentTab';

const API_BASE = 'http://localhost:8000';
const FIXED_SEED = 42;

// Per-model status reported by the backend (GET /models)
interface ModelStatus {
  status: 'ready' | 'pending' | 'missing' | 'error';
  weights_path: string;
  error: string | null;
}

interface ExplainResponse {
  xai_method: XaiMethodId;
  heatmap_image: string;
  summary: string;
  scores?: Record<string, number>;
}

// Box-Muller transform to sample from Standard Normal N(0, 1) clamped to [-3, 3]
function sampleStandardNormal(): number {
  let u = 0;
  let v = 0;
  while (u === 0) u = Math.random();
  while (v === 0) v = Math.random();
  const z = Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
  return Number(Math.max(-3, Math.min(3, z)).toFixed(2));
}

export default function App() {
  // Navigation & Backend Connection Status
  const [activeTab, setActiveTab] = useState<'studio' | 'compare' | 'agent'>('studio');
  const [backendOnline, setBackendOnline] = useState<boolean>(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Studio Model Selection State
  const [selectedFamily, setSelectedFamily] = useState<ModelFamily>('diffusion');
  const familyModels = useMemo(
    () => MODELS.filter((m) => m.family === selectedFamily),
    [selectedFamily]
  );
  const [selectedModelId, setSelectedModelId] = useState<string>(familyModels[0].id);
  const currentModel = useMemo(
    () => MODELS.find((m) => m.id === selectedModelId) || familyModels[0],
    [selectedModelId, familyModels]
  );

  // Dynamic Input States (Standard Normal Latent z in [-3, 3])
  const [prompt, setPrompt] = useState('a clear glass bottle sitting on a wooden table by a window');
  const [seed, setSeed] = useState<number>(FIXED_SEED);
  const [latentZ, setLatentZ] = useState<number>(0.45);
  const [latentZ2, setLatentZ2] = useState<number>(-1.25);
  const [alpha, setAlpha] = useState<number>(0.5);
  const [selectedClass, setSelectedClass] = useState<string>('cup');
  const [cycleFrom, setCycleFrom] = useState<string>('cup');
  const [cycleTo, setCycleTo] = useState<string>('bottle');
  const [uploadedImage, setUploadedImage] = useState<string | null>(null);

  // Generation Output State
  const [loading, setLoading] = useState(false);
  const [outputImages, setOutputImages] = useState<string[]>([]);

  // Compare 4 Families State (User chooses 1 model per family)
  const [compareSelection, setCompareSelection] = useState<Record<ModelFamily, string>>({
    diffusion: 'diffusion_ft',
    gans: 'conditional_gan',
    autoencoders: 'vae',
    autoregressive: 'ar_nade',
  });
  const [compareResults, setCompareResults] = useState<Record<string, string[]>>({});

  // XAI Inspector State
  const [activeXai, setActiveXai] = useState<XaiMethodId>('input_perturbation');
  const [xaiResult, setXaiResult] = useState<ExplainResponse | null>(null);
  const [heatmapOpacity, setHeatmapOpacity] = useState<number>(0.65);
  const [selectedToken, setSelectedToken] = useState<string>('transparent');
  const [mutedChannel, setMutedChannel] = useState<boolean>(false);
  const [xaiLoading, setXaiLoading] = useState(false);

  // Which models actually have weights on the server
  const [modelStatus, setModelStatus] = useState<Record<string, ModelStatus>>({});
  const refreshStatus = useCallback(async () => {
    try {
      const res = await fetch(`${API_BASE}/models`);
      if (!res.ok) return;
      const list = await res.json();
      const next: Record<string, ModelStatus> = {};
      for (const m of list) {
        if (m.frontend_id) {
          next[m.frontend_id] = {
            status: m.status,
            weights_path: m.weights_path,
            error: m.error ?? null,
          };
        }
      }
      setModelStatus(next);
    } catch {
      /* backend offline: the health badge already shows it */
    }
  }, []);
  const isUnavailable = (id: string) =>
    modelStatus[id]?.status === 'missing' || modelStatus[id]?.status === 'error';

  const compareNeedsImage = useMemo(() => {
    return Object.values(compareSelection).some((id) => {
      const spec = MODELS.find((m) => m.id === id);
      return spec?.inputMode === 'image_to_image' || spec?.inputMode === 'cycle_image';
    });
  }, [compareSelection]);

  useEffect(() => {
    document.title = 'PRISM';
    fetch(`${API_BASE}/health`)
      .then((res) => setBackendOnline(res.ok))
      .catch(() => setBackendOnline(false));
    refreshStatus();
  }, [refreshStatus]);

  // Re-check which weights exist when the model or tab changes (so freshly uploaded weights show up)
  useEffect(() => {
    refreshStatus();
  }, [selectedModelId, activeTab, refreshStatus]);

  const handleFamilyChange = (fam: ModelFamily) => {
    setSelectedFamily(fam);
    const first = MODELS.find((m) => m.family === fam)!;
    setSelectedModelId(first.id);
    setActiveXai(first.supportedXai[0]);
    setOutputImages([]);
    setXaiResult(null);
    setErrorMsg(null);
  };

  const handleModelChange = (id: string) => {
    setSelectedModelId(id);
    const spec = MODELS.find((m) => m.id === id)!;
    if (!spec.supportedXai.includes(activeXai)) {
      setActiveXai(spec.supportedXai[0]);
    }
    setOutputImages([]);
    setXaiResult(null);
    setErrorMsg(null);
  };

  const handleImageUpload = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => setUploadedImage(reader.result as string);
    reader.readAsDataURL(file);
  };

  // POST /generate -> Single Model Inference
  const handleRunModel = async () => {
    setLoading(true);
    setErrorMsg(null);
    setXaiResult(null);

    const payload = {
      model_id: currentModel.id,
      prompt,
      latent_z: latentZ,
      latent_z2: latentZ2,
      seed,
      seed_2: seed,
      alpha,
      target_class: selectedClass,
      cycle_from: cycleFrom,
      cycle_to: cycleTo,
      input_image: uploadedImage,
    };

    try {
      const res = await fetch(`${API_BASE}/generate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Server error (${res.status})`);
      }

      const data = await res.json();
      setBackendOnline(true);
      setOutputImages(data.images || []);
    } catch (err: any) {
      setBackendOnline(false);
      setErrorMsg(err.message || 'Failed to connect to FastAPI at http://localhost:8000');
    } finally {
      setLoading(false);
    }
  };

  // POST /explain -> XAI Technique Inference
  const handleRunXai = async (
    methodId: XaiMethodId,
    tokenOverride?: string,
    muteOverride?: boolean
  ) => {
    setActiveXai(methodId);
    setXaiLoading(true);
    setErrorMsg(null);

    const activeWord = tokenOverride ?? selectedToken;
    const isMuted = muteOverride ?? mutedChannel;

    try {
      const res = await fetch(`${API_BASE}/explain`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model_id: currentModel.id,
          xai_method: methodId,
          prompt,
          latent_z: latentZ,
          seed,
          target_class: selectedClass,
          target_token: activeWord,
          mute_channel: isMuted,
          input_image: uploadedImage,
        }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `XAI error (${res.status})`);
      }

      const data: ExplainResponse = await res.json();
      setXaiResult(data);
    } catch (err: any) {
      setErrorMsg(err.message || 'Failed to run XAI endpoint');
    } finally {
      setXaiLoading(false);
    }
  };

  // POST /compare -> Runs the 4 chosen models (1 per family)
  const handleRunComparison = async () => {
    setLoading(true);
    setErrorMsg(null);

    try {
      const res = await fetch(`${API_BASE}/compare`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          selected_models: compareSelection,
          prompt,
          latent_z: latentZ,
          latent_z2: latentZ2,
          seed,
          seed_2: seed,
          alpha,
          target_class: selectedClass,
          cycle_from: cycleFrom,
          cycle_to: cycleTo,
          input_image: uploadedImage,
        }),
      });

      if (!res.ok) {
        const errData = await res.json().catch(() => ({}));
        throw new Error(errData.detail || `Comparison endpoint error (${res.status})`);
      }

      const data = await res.json();
      setBackendOnline(true);
      setCompareResults(data.results || {});
      const failed = Object.values(data.errors || {}) as string[];
      if (failed.length) setErrorMsg(failed.join(' | '));
    } catch (err: any) {
      setBackendOnline(false);
      setErrorMsg(err.message || 'Failed to reach /compare endpoint');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 flex flex-col">
      {/* Top Navbar */}
      <header className="border-b border-slate-800 bg-slate-900/80 backdrop-blur px-6 py-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-3">
          <div className="p-1.5 rounded-lg bg-cyan-500/10 border border-cyan-500/30 flex items-center justify-center">
            <img src="/logo.png" alt="PRISM Logo" className="w-8 h-8 object-contain" />
          </div>
          <div>
            <h1 className="text-xl font-extrabold tracking-wider text-white">PRISM</h1>
            <p className="text-xs text-slate-400">
              Transparent Object Generation & Explainable AI Studio
            </p>
          </div>
        </div>

        {/* Navigation Tabs + FastAPI Status */}
        <div className="flex items-center gap-3">
          <div className="flex bg-slate-950 p-1 rounded-lg border border-slate-800">
            <button
              onClick={() => setActiveTab('studio')}
              className={`px-3 py-1.5 rounded-md text-sm font-medium flex items-center gap-2 transition ${activeTab === 'studio'
                ? 'bg-cyan-500 text-slate-950 font-semibold'
                : 'text-slate-400 hover:text-white'
                }`}
            >
              <Sliders className="w-4 h-4" /> Studio
            </button>
            <button
              onClick={() => setActiveTab('compare')}
              className={`px-3 py-1.5 rounded-md text-sm font-medium flex items-center gap-2 transition ${activeTab === 'compare'
                ? 'bg-cyan-500 text-slate-950 font-semibold'
                : 'text-slate-400 hover:text-white'
                }`}
            >
              <Grid className="w-4 h-4" /> Compare 4 Families
            </button>
            <button
              onClick={() => setActiveTab('agent')}
              className={`px-3 py-1.5 rounded-md text-sm font-medium flex items-center gap-2 transition ${activeTab === 'agent'
                ? 'bg-cyan-500 text-slate-950 font-semibold'
                : 'text-slate-400 hover:text-white'
                }`}
            >
              <Bot className="w-4 h-4" /> Agent
            </button>
          </div>

          <div
            className={`px-3 py-1.5 rounded-lg text-xs font-semibold border flex items-center gap-1.5 ${backendOnline
              ? 'bg-emerald-500/10 border-emerald-500/40 text-emerald-400'
              : 'bg-rose-500/10 border-rose-500/40 text-rose-300'
              }`}
          >
            <Server className="w-3.5 h-3.5" />
            {backendOnline ? 'FastAPI Connected' : 'FastAPI Offline'}
          </div>
        </div>
      </header>

      {/* Error Banner */}
      {errorMsg && (
        <div className="max-w-7xl w-full mx-auto px-6 pt-4">
          <div className="bg-rose-500/10 border border-rose-500/40 text-rose-200 px-4 py-3 rounded-xl text-xs flex items-center gap-2">
            <AlertCircle className="w-4 h-4 text-rose-400 shrink-0" />
            <span>{errorMsg}</span>
          </div>
        </div>
      )}

      {/* TAB 3: GEMINI IMAGE AGENT */}
      {activeTab === 'agent' ? (
        <AgentTab apiBase={API_BASE} />
      ) : /* TAB 1: SINGLE MODEL & XAI STUDIO */ activeTab === 'studio' ? (
        <main className="flex-1 max-w-7xl w-full mx-auto p-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
          {/* LEFT PANEL: MODEL SELECTOR & DYNAMIC INPUT FORM (4 Cols) */}
          <section className="lg:col-span-4 space-y-5">
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-cyan-400">
                <Layers className="w-4 h-4" /> 1. Choose Architecture
              </div>

              {/* Family Pills */}
              <div className="grid grid-cols-2 gap-2">
                {(
                  [
                    ['diffusion', 'Diffusion (1)'],
                    ['gans', 'GANs (6)'],
                    ['autoencoders', 'Autoencoders (6)'],
                    ['autoregressive', 'Autoregressive (3)'],
                  ] as [ModelFamily, string][]
                ).map(([fam, label]) => (
                  <button
                    key={fam}
                    onClick={() => handleFamilyChange(fam)}
                    className={`px-3 py-2 rounded-lg text-xs font-medium border text-left transition ${selectedFamily === fam
                      ? 'bg-cyan-500/15 border-cyan-400 text-cyan-300'
                      : 'bg-slate-950 border-slate-800 text-slate-400 hover:border-slate-700'
                      }`}
                  >
                    {label}
                  </button>
                ))}
              </div>

              {/* Variant Dropdown */}
              <div>
                <label className="block text-xs text-slate-400 mb-1.5">Model Variant</label>
                <select
                  value={currentModel.id}
                  onChange={(e) => handleModelChange(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2.5 text-sm focus:outline-none focus:border-cyan-400"
                >
                  {familyModels.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.name}
                      {isUnavailable(m.id) ? ' — not available' : ''}
                    </option>
                  ))}
                </select>
                <p className="text-xs text-slate-400 mt-2 leading-relaxed">
                  {currentModel.description}
                </p>

                {isUnavailable(currentModel.id) ? (
                  <div className="mt-3 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-200 flex items-start gap-2">
                    <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                    <div className="space-y-1 min-w-0">
                      <div className="font-semibold">
                        {modelStatus[currentModel.id]?.status === 'missing'
                          ? 'This model does not exist yet'
                          : 'This model failed to load'}
                      </div>
                      <div className="text-rose-300/80 break-all">
                        {modelStatus[currentModel.id]?.status === 'missing'
                          ? `Weights not found: ${modelStatus[currentModel.id]?.weights_path}`
                          : modelStatus[currentModel.id]?.error}
                      </div>
                      <button onClick={refreshStatus} className="underline text-rose-100">
                        Check again
                      </button>
                    </div>
                  </div>
                ) : modelStatus[currentModel.id] ? (
                  <div className="mt-3 text-xs flex items-center gap-1.5 text-emerald-400">
                    <CheckCircle2 className="w-3.5 h-3.5" />
                    {modelStatus[currentModel.id].status === 'ready'
                      ? 'Model loaded'
                      : 'Weights found - loads on first run'}
                  </div>
                ) : null}
              </div>
            </div>

            {/* DYNAMIC INPUT BOX */}
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
              <div className="flex items-center justify-between">
                <span className="text-sm font-semibold text-cyan-400">2. Model Inputs</span>
                <span className="text-[11px] px-2 py-0.5 rounded bg-slate-800 text-slate-300 font-mono">
                  {currentModel.inputMode}
                </span>
              </div>

              {/* Input Type A: Text Prompt (Diffusion) */}
              {currentModel.inputMode === 'text_prompt' && (
                <div className="space-y-3">
                  <label className="block text-xs text-slate-400">Text Prompt</label>
                  <textarea
                    rows={3}
                    value={prompt}
                    onChange={(e) => setPrompt(e.target.value)}
                    placeholder="Describe a transparent object..."
                    className="w-full bg-slate-950 border border-slate-700 rounded-lg p-3 text-sm focus:outline-none focus:border-cyan-400"
                  />
                  <div className="flex flex-wrap gap-1.5">
                    {[
                      'A clear glass goblet on a wooden table',
                      'A translucent glass prism refracting light',
                      'A transparent blue glass bottle',
                    ].map((preset) => (
                      <button
                        key={preset}
                        onClick={() => setPrompt(preset)}
                        className="text-[11px] bg-slate-950 hover:bg-slate-800 border border-slate-800 px-2 py-1 rounded text-slate-300"
                      >
                        {preset}
                      </button>
                    ))}
                  </div>
                  <div className="flex items-center gap-2">
                    <label className="text-xs text-slate-400">Seed</label>
                    <input
                      type="number"
                      value={seed}
                      onChange={(e) => setSeed(Math.max(0, Math.floor(Number(e.target.value) || 0)))}
                      className="w-28 bg-slate-950 border border-slate-700 rounded-lg px-2 py-1.5 text-sm font-mono"
                    />
                    <button
                      onClick={() => setSeed(Math.floor(Math.random() * 1_000_000))}
                      className="px-2.5 py-1.5 bg-slate-800 hover:bg-slate-700 rounded-lg text-xs flex items-center gap-1.5 text-slate-200 transition"
                    >
                      <Shuffle className="w-3.5 h-3.5 text-cyan-400" /> Random
                    </button>
                  </div>
                  <p className="text-[11px] text-slate-500">
                    The fine-tuning trigger word <span className="font-mono">ai442_glass</span> is added
                    automatically. Same prompt + same seed = same image.
                  </p>
                </div>
              )}

              {/* Input Type B: Normal Noise z in [-3, 3] Only */}
              {currentModel.inputMode === 'seed_only' && (
                <div className="space-y-3">
                  <div>
                    <div className="flex justify-between text-xs text-slate-400 mb-1">
                      <span>Latent Noise z ~ N(0, 1)</span>
                      <span className="font-mono text-cyan-400">{latentZ.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={-3}
                      max={3}
                      step={0.05}
                      value={latentZ}
                      onChange={(e) => setLatentZ(Number(e.target.value))}
                      className="w-full accent-cyan-400"
                    />
                    <div className="flex justify-between text-[10px] text-slate-500 font-mono">
                      <span>-3.0 (-3σ)</span>
                      <span>0.0 (μ)</span>
                      <span>+3.0 (+3σ)</span>
                    </div>
                  </div>

                  <button
                    onClick={() => setLatentZ(sampleStandardNormal())}
                    className="w-full py-2 bg-slate-800 hover:bg-slate-700 rounded-lg text-xs flex items-center justify-center gap-1.5 text-slate-200 transition"
                  >
                    <Shuffle className="w-3.5 h-3.5 text-cyan-400" /> Sample z ~ N(0, 1)
                  </button>
                </div>
              )}

              {/* Input Type C: Class + Normal Noise z in [-3, 3] (Conditional GAN) */}
              {currentModel.inputMode === 'class_seed' && (
                <div className="space-y-3">
                  <div>
                    <label className="block text-xs text-slate-400 mb-1.5">Object Class</label>
                    <div className="grid grid-cols-3 gap-2">
                      {CGAN_CLASSES.map((cls) => (
                        <button
                          key={cls}
                          onClick={() => setSelectedClass(cls)}
                          className={`py-2 rounded-lg text-xs font-medium capitalize border transition ${selectedClass === cls
                            ? 'bg-cyan-500 text-slate-950 border-cyan-400 font-bold'
                            : 'bg-slate-950 border-slate-800 text-slate-300'
                            }`}
                        >
                          {cls}
                        </button>
                      ))}
                    </div>
                  </div>

                  <div>
                    <div className="flex justify-between text-xs text-slate-400 mb-1">
                      <span>Latent Noise z ~ N(0, 1)</span>
                      <span className="font-mono text-cyan-400">{latentZ.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={-3}
                      max={3}
                      step={0.05}
                      value={latentZ}
                      onChange={(e) => setLatentZ(Number(e.target.value))}
                      className="w-full accent-cyan-400"
                    />
                    <div className="flex justify-between text-[10px] text-slate-500 font-mono">
                      <span>-3.0</span>
                      <span>0.0</span>
                      <span>+3.0</span>
                    </div>
                  </div>

                  <button
                    onClick={() => setLatentZ(sampleStandardNormal())}
                    className="w-full py-2 bg-slate-800 hover:bg-slate-700 rounded-lg text-xs flex items-center justify-center gap-1.5 text-slate-200 transition"
                  >
                    <Shuffle className="w-3.5 h-3.5 text-cyan-400" /> Sample z ~ N(0, 1)
                  </button>
                </div>
              )}

              {/* Input Type D: Two Latent Points in [-3, 3] + Interpolation (Latent Walk GAN) */}
              {currentModel.inputMode === 'two_seeds' && (
                <div className="space-y-3">
                  <div className="grid grid-cols-2 gap-3">
                    <div>
                      <label className="block text-xs text-slate-400 mb-1">
                        Start z₁ ∈ [-3, 3]
                      </label>
                      <input
                        type="number"
                        min={-3}
                        max={3}
                        step={0.1}
                        value={latentZ}
                        onChange={(e) =>
                          setLatentZ(Math.max(-3, Math.min(3, Number(e.target.value))))
                        }
                        className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm"
                      />
                    </div>
                    <div>
                      <label className="block text-xs text-slate-400 mb-1">
                        End z₂ ∈ [-3, 3]
                      </label>
                      <input
                        type="number"
                        min={-3}
                        max={3}
                        step={0.1}
                        value={latentZ2}
                        onChange={(e) =>
                          setLatentZ2(Math.max(-3, Math.min(3, Number(e.target.value))))
                        }
                        className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm"
                      />
                    </div>
                  </div>

                  <button
                    onClick={() => {
                      setLatentZ(sampleStandardNormal());
                      setLatentZ2(sampleStandardNormal());
                    }}
                    className="w-full py-1.5 bg-slate-800 hover:bg-slate-700 rounded-lg text-xs flex items-center justify-center gap-1.5 text-slate-200 transition"
                  >
                    <Shuffle className="w-3.5 h-3.5 text-cyan-400" /> Sample z₁ & z₂
                  </button>

                  <div>
                    <div className="flex justify-between text-xs text-slate-400 mb-1">
                      <span>Interpolation α</span>
                      <span className="font-mono text-cyan-400">{alpha.toFixed(2)}</span>
                    </div>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={alpha}
                      onChange={(e) => setAlpha(Number(e.target.value))}
                      className="w-full accent-cyan-400"
                    />
                  </div>
                </div>
              )}

              {/* Input Type E & F: Image Upload + Optional CycleGAN Direction Toggle */}
              {(currentModel.inputMode === 'image_to_image' ||
                currentModel.inputMode === 'cycle_image') && (
                  <div className="space-y-3">
                    <label className="flex flex-col items-center justify-center border-2 border-dashed border-slate-700 hover:border-cyan-400 rounded-xl p-4 cursor-pointer bg-slate-950/60 transition">
                      <Upload className="w-5 h-5 text-cyan-400 mb-1" />
                      <span className="text-xs text-slate-300">
                        {uploadedImage ? 'Change Input Image' : 'Upload Transparent Object Image'}
                      </span>
                      <input
                        type="file"
                        accept="image/*"
                        onChange={handleImageUpload}
                        className="hidden"
                      />
                    </label>

                    {currentModel.inputMode === 'cycle_image' && (
                      <div className="bg-slate-950 p-3 rounded-lg border border-slate-800 space-y-2">
                        <span className="text-xs text-slate-400 block">Translation Direction</span>
                        <div className="flex items-center gap-2">
                          <select
                            value={cycleFrom}
                            onChange={(e) => setCycleFrom(e.target.value)}
                            className="flex-1 bg-slate-900 border border-slate-700 rounded px-2 py-1.5 text-xs capitalize"
                          >
                            {CGAN_CLASSES.map((c) => (
                              <option key={c} value={c}>
                                {c}
                              </option>
                            ))}
                          </select>
                          <button
                            onClick={() => {
                              setCycleFrom(cycleTo);
                              setCycleTo(cycleFrom);
                            }}
                            title="Swap Direction"
                            className="p-1.5 bg-slate-800 hover:bg-cyan-500 hover:text-slate-950 rounded transition"
                          >
                            <ArrowLeftRight className="w-4 h-4" />
                          </button>
                          <select
                            value={cycleTo}
                            onChange={(e) => setCycleTo(e.target.value)}
                            className="flex-1 bg-slate-900 border border-slate-700 rounded px-2 py-1.5 text-xs capitalize"
                          >
                            {CGAN_CLASSES.map((c) => (
                              <option key={c} value={c}>
                                {c}
                              </option>
                            ))}
                          </select>
                        </div>
                      </div>
                    )}
                  </div>
                )}

              {/* Run Button */}
              <button
                onClick={handleRunModel}
                disabled={
                  loading ||
                  isUnavailable(currentModel.id) ||
                  ((currentModel.inputMode === 'image_to_image' ||
                    currentModel.inputMode === 'cycle_image') &&
                    !uploadedImage)
                }
                className="w-full py-3 rounded-xl bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold text-sm flex items-center justify-center gap-2 transition cursor-pointer disabled:opacity-50"
              >
                <Play className="w-4 h-4 fill-current" />
                {loading
                  ? currentModel.family === 'diffusion'
                    ? 'Generating (may take a few seconds)...'
                    : 'Running...'
                  : isUnavailable(currentModel.id)
                    ? 'Model does not exist'
                    : (currentModel.inputMode === 'image_to_image' ||
                      currentModel.inputMode === 'cycle_image') &&
                      !uploadedImage
                      ? 'Upload an image to run'
                      : `Run ${currentModel.name}`}
              </button>
            </div>
          </section>

          {/* RIGHT PANEL: VISUAL OUTPUT & XAI INSPECTOR (8 Cols) */}
          <section className="lg:col-span-8 space-y-6">
            {/* Output Viewer Card */}
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-5">
              <div className="flex items-center justify-between mb-4">
                <h2 className="text-sm font-semibold text-slate-200">Generated Visual Output</h2>
                {xaiResult?.heatmap_image && (
                  <div className="flex items-center gap-2 text-xs">
                    <span className="text-slate-400">Heatmap Opacity:</span>
                    <input
                      type="range"
                      min={0}
                      max={1}
                      step={0.05}
                      value={heatmapOpacity}
                      onChange={(e) => setHeatmapOpacity(Number(e.target.value))}
                      className="w-24 accent-amber-400"
                    />
                  </div>
                )}
              </div>

              {outputImages.length === 0 ? (
                <div className="h-80 rounded-xl border border-dashed border-slate-800 bg-slate-950/40" />
              ) : (
                <div
                  className={`grid gap-4 ${currentModel.outputMode === 'single'
                    ? 'grid-cols-1 max-w-md mx-auto'
                    : 'grid-cols-2'
                    }`}
                >
                  {/* Before Image (for Autoencoders & CycleGAN) */}
                  {currentModel.outputMode === 'before_after' && uploadedImage && (
                    <div className="space-y-1.5">
                      <span className="text-xs text-slate-400 block">Input Image</span>
                      <img
                        src={uploadedImage}
                        alt="Input"
                        className="w-full aspect-square object-cover rounded-xl border border-slate-800"
                      />
                    </div>
                  )}

                  {/* Generated Image(s) + Optional XAI Overlay */}
                  {outputImages.map((imgSrc, idx) => (
                    <div key={idx} className="space-y-1.5">
                      <span className="text-xs text-slate-400 block">
                        {currentModel.outputMode === 'before_after' ? 'Model Output' : 'Generated Image'}
                      </span>
                      <div className="relative rounded-xl overflow-hidden border border-slate-700 aspect-square bg-slate-950">
                        <img
                          src={imgSrc}
                          alt="Generated"
                          className="w-full h-full object-cover"
                        />
                        {xaiResult?.heatmap_image && idx === 0 && (
                          <img
                            src={xaiResult.heatmap_image}
                            alt="XAI Overlay"
                            style={{ opacity: heatmapOpacity }}
                            className="absolute inset-0 w-full h-full object-cover pointer-events-none transition-opacity"
                          />
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              )}
            </div>

            {/* XAI INSPECTOR PANEL */}
            <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
              <div className="flex items-center justify-between">
                <div className="flex items-center gap-2 text-sm font-semibold text-amber-400">
                  <Eye className="w-4 h-4" /> Explainable AI (XAI) Inspector
                </div>
                <span className="text-xs text-slate-400">
                  {currentModel.supportedXai.length} compatible techniques
                </span>
              </div>

              {/* Compatible XAI Method Buttons */}
              <div className="flex flex-wrap gap-2">
                {currentModel.supportedXai.map((methodId) => {
                  const info = XAI_METHODS[methodId];
                  const isActive = activeXai === methodId;
                  return (
                    <button
                      key={methodId}
                      onClick={() => handleRunXai(methodId)}
                      disabled={outputImages.length === 0 || xaiLoading}
                      className={`px-3 py-2 rounded-lg text-xs font-medium border transition flex flex-col items-start disabled:opacity-40 ${isActive
                        ? 'bg-amber-500/15 border-amber-400 text-amber-300'
                        : 'bg-slate-950 border-slate-800 text-slate-300 hover:border-slate-700'
                        }`}
                    >
                      <span>{info.name}</span>
                      <span className="text-[10px] text-slate-400">{info.badge}</span>
                    </button>
                  );
                })}
              </div>

              {/* Contextual Controls & Returned XAI Metrics */}
              <div className="bg-slate-950 border border-slate-800 rounded-lg p-4 text-xs space-y-3">
                <p className="text-slate-300">{XAI_METHODS[activeXai].description}</p>

                {activeXai === 'cross_attention' && currentModel.inputMode === 'text_prompt' && (
                  <div className="space-y-1.5">
                    <span className="text-slate-400 block">
                      Click a prompt word to inspect its spatial attention:
                    </span>
                    <div className="flex flex-wrap gap-1.5">
                      {prompt.split(/\s+/).map((word, i) => (
                        <button
                          key={i}
                          onClick={() => {
                            setSelectedToken(word);
                            handleRunXai('cross_attention', word);
                          }}
                          className={`px-2.5 py-1 rounded border font-mono ${selectedToken === word
                            ? 'bg-amber-400 text-slate-950 border-amber-300 font-bold'
                            : 'bg-slate-900 border-slate-700 text-slate-200'
                            }`}
                        >
                          {word}
                        </button>
                      ))}
                    </div>
                  </div>
                )}

                {activeXai === 'channel_ablation' && (
                  <div className="flex items-center justify-between">
                    <span className="text-slate-400">
                      Top feature channels (muted at a middle layer)
                    </span>
                    <button
                      onClick={() => {
                        const nextMuted = !mutedChannel;
                        setMutedChannel(nextMuted);
                        handleRunXai('channel_ablation', undefined, nextMuted);
                      }}
                      className={`px-3 py-1 rounded font-semibold ${mutedChannel
                        ? 'bg-rose-500 text-white'
                        : 'bg-slate-800 text-slate-200 hover:bg-slate-700'
                        }`}
                    >
                      {mutedChannel ? 'Channel Muted (Click to Restore)' : 'Mute Top Channel'}
                    </button>
                  </div>
                )}

                {xaiResult && (
                  <div className="pt-2 border-t border-slate-800 space-y-2">
                    <div className="flex items-center gap-1.5 text-emerald-400">
                      <CheckCircle2 className="w-4 h-4" />
                      <span>{xaiResult.summary}</span>
                    </div>

                    {xaiResult.scores && (
                      <div className="space-y-1.5 pt-1">
                        {Object.entries(xaiResult.scores).map(([label, val]) => (
                          <div key={label} className="flex items-center gap-2">
                            <span className="w-24 truncate font-mono text-slate-400">{label}</span>
                            <div className="flex-1 h-2 bg-slate-900 rounded-full overflow-hidden">
                              <div
                                className="h-full bg-amber-400"
                                style={{ width: `${Math.min(100, Math.round(val * 100))}%` }}
                              />
                            </div>
                            <span className="w-10 text-right font-mono text-slate-300">
                              {(val * 100).toFixed(0)}%
                            </span>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          </section>
        </main>
      ) : (
        /* TAB 2: CUSTOMIZABLE CROSS-FAMILY COMPARISON ARENA */
        <main className="flex-1 max-w-7xl w-full mx-auto p-6 space-y-6">
          {/* Shared Conditioning Controls */}
          <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
            <div className="grid grid-cols-1 md:grid-cols-12 gap-4 items-end">
              {/* Shared Prompt */}
              <div className="md:col-span-5">
                <label className="block text-xs text-slate-400 mb-1">
                  Prompt (for Diffusion)
                </label>
                <input
                  type="text"
                  value={prompt}
                  onChange={(e) => setPrompt(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3.5 py-2 text-sm"
                  placeholder="A transparent crystal cup..."
                />
              </div>

              {/* Shared Class */}
              <div className="md:col-span-2">
                <label className="block text-xs text-slate-400 mb-1">
                  Class (cGAN / Cycle)
                </label>
                <select
                  value={selectedClass}
                  onChange={(e) => setSelectedClass(e.target.value)}
                  className="w-full bg-slate-950 border border-slate-700 rounded-lg px-3 py-2 text-sm capitalize"
                >
                  {CGAN_CLASSES.map((c) => (
                    <option key={c} value={c}>
                      {c}
                    </option>
                  ))}
                </select>
              </div>

              {/* Shared Latent z in [-3, 3] */}
              <div className="md:col-span-3">
                <div className="flex justify-between text-xs text-slate-400 mb-1">
                  <span>Latent z ∈ [-3, 3]</span>
                  <span className="font-mono text-cyan-400">{latentZ.toFixed(2)}</span>
                </div>
                <div className="flex items-center gap-2">
                  <input
                    type="range"
                    min={-3}
                    max={3}
                    step={0.05}
                    value={latentZ}
                    onChange={(e) => setLatentZ(Number(e.target.value))}
                    className="flex-1 accent-cyan-400"
                  />
                  <button
                    onClick={() => setLatentZ(sampleStandardNormal())}
                    title="Sample z ~ N(0, 1)"
                    className="p-2 bg-slate-800 hover:bg-slate-700 rounded-lg text-xs"
                  >
                    <Shuffle className="w-3.5 h-3.5" />
                  </button>
                </div>
              </div>

              {/* Run Comparison Button */}
              <div className="md:col-span-2">
                <button
                  onClick={handleRunComparison}
                  disabled={loading}
                  className="w-full py-2.5 px-4 rounded-lg bg-cyan-500 hover:bg-cyan-400 text-slate-950 font-bold text-sm disabled:opacity-50"
                >
                  {loading ? 'Running...' : 'Compare 4'}
                </button>
              </div>
            </div>

            {/* Optional Input Image Uploader when an Autoencoder or CycleGAN is picked */}
            {compareNeedsImage && (
              <div className="pt-2 border-t border-slate-800 flex items-center justify-between gap-4">
                <span className="text-xs text-slate-400">
                  One or more selected models take an input image (Autoencoder / CycleGAN):
                </span>
                <label className="px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-cyan-300 cursor-pointer flex items-center gap-1.5">
                  <Upload className="w-3.5 h-3.5" />
                  {uploadedImage ? 'Image Ready (Change)' : 'Upload Input Image'}
                  <input
                    type="file"
                    accept="image/*"
                    onChange={handleImageUpload}
                    className="hidden"
                  />
                </label>
              </div>
            )}
          </div>

          {/* 4-Family Selectable Model Cards */}
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-5">
            {(
              [
                ['diffusion', '1. Diffusion'],
                ['gans', '2. GANs'],
                ['autoencoders', '3. Autoencoders'],
                ['autoregressive', '4. Autoregressive'],
              ] as [ModelFamily, string][]
            ).map(([family, familyLabel]) => {
              const options = MODELS.filter((m) => m.family === family);
              const chosenId = compareSelection[family];
              const imgs = compareResults[family] || [];

              return (
                <div
                  key={family}
                  className="bg-slate-900 border border-slate-800 rounded-xl p-4 space-y-3"
                >
                  <div className="space-y-1.5">
                    <span className="text-xs font-semibold text-cyan-400 block">
                      {familyLabel}
                    </span>
                    <select
                      value={chosenId}
                      onChange={(e) =>
                        setCompareSelection((prev) => ({
                          ...prev,
                          [family]: e.target.value,
                        }))
                      }
                      className="w-full bg-slate-950 border border-slate-700 rounded-lg px-2.5 py-1.5 text-xs focus:outline-none focus:border-cyan-400"
                    >
                      {options.map((opt) => (
                        <option key={opt.id} value={opt.id}>
                          {opt.name}
                          {isUnavailable(opt.id) ? ' — not available' : ''}
                        </option>
                      ))}
                    </select>
                    {isUnavailable(chosenId) && (
                      <p className="text-[11px] text-rose-300">
                        Model does not exist yet (weights missing)
                      </p>
                    )}
                  </div>

                  {/* Output Image Frame */}
                  <div className="aspect-square rounded-lg bg-slate-950/60 border border-slate-800 overflow-hidden">
                    {imgs.length === 1 && (
                      <img
                        src={imgs[0]}
                        alt={chosenId}
                        className="w-full h-full object-cover"
                      />
                    )}
                    {imgs.length >= 2 && (
                      <div className="grid grid-cols-2 h-full gap-0.5">
                        <img
                          src={imgs[0]}
                          alt="Domain A"
                          className="w-full h-full object-cover"
                        />
                        <img
                          src={imgs[1]}
                          alt="Domain B"
                          className="w-full h-full object-cover"
                        />
                      </div>
                    )}
                  </div>
                </div>
              );
            })}
          </div>
        </main>
      )}
    </div>
  );
}