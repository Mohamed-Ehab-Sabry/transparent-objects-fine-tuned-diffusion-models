// frontend/src/AgentTab.tsx
// "Agent" tab: type a goal, the Gemini agent drives OUR generative models on the backend
// (diffusion, GANs, autoencoders, VAE, CycleGAN, autoregressive) and every step is streamed here
// (POST /agent/run -> Server-Sent Events).
import { useCallback, useEffect, useRef, useState } from 'react';
import { Bot, Play, Square, Sparkles, AlertCircle, CheckCircle2 } from 'lucide-react';

interface Props {
    apiBase: string;
}

type Scores = Record<string, number>;

interface GalleryItem {
    image_id: string;
    model_id: string | null;
    average: number | null;
    image: string;
}

interface ModelRow {
    model_id: string;
    family: string;
    inputs: string;
    available: boolean;
    status: string;
}

type AgentEvent =
    | { type: 'thought'; text: string }
    | {
        type: 'step';
        name: string;
        args: Record<string, unknown>;
        result: Record<string, unknown>;
        image?: string | null;
        heatmap?: string | null;
        image_id?: string;
        model_id?: string | null;
        prompt?: string | null;
        seed?: number;
        guidance_scale?: number | null;
        scores?: Scores;
        average?: number;
        verdict?: string;
        notes?: string;
    }
    | {
        type: 'done';
        best_image_id: string | null;
        best_model_id?: string | null;
        final_prompt?: string | null;
        summary: string;
        image?: string | null;
        gallery?: GalleryItem[];
    }
    | { type: 'error'; message: string };

interface AgentStatus {
    configured: boolean;
    model: string | null;
    busy: boolean;
}

interface BackendModel {
    frontend_id: string | null;
    status: string;
}

const EXAMPLES = [
    'Make a photorealistic crystal prism refracting sunlight on a wooden table',
    'Compare how every available model renders a glass bottle and rank them',
    'Generate a glass cup with the diffusion model, then reconstruct it with each autoencoder',
    'Which model renders caustics best? Explain the winner with XAI',
];

export default function AgentTab({ apiBase }: Props) {
    const [goal, setGoal] = useState(EXAMPLES[0]);
    const [events, setEvents] = useState<AgentEvent[]>([]);
    const [running, setRunning] = useState(false);
    const [error, setError] = useState<string | null>(null);
    const [status, setStatus] = useState<AgentStatus | null>(null);
    const [backendModels, setBackendModels] = useState<BackendModel[]>([]);
    const abortRef = useRef<AbortController | null>(null);
    const bottomRef = useRef<HTMLDivElement | null>(null);

    // Is the Gemini key configured? Which of our models have weights?
    useEffect(() => {
        fetch(`${apiBase}/agent/status`)
            .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
            .then(setStatus)
            .catch(() => setStatus(null));
        fetch(`${apiBase}/models`)
            .then((r) => (r.ok ? r.json() : []))
            .then((list: BackendModel[]) => setBackendModels(list.filter((m) => m.frontend_id)))
            .catch(() => setBackendModels([]));
    }, [apiBase, running]);

    // Keep the newest step in view while the agent works
    useEffect(() => {
        bottomRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' });
    }, [events.length]);

    const stop = useCallback(() => {
        abortRef.current?.abort();
    }, []);

    useEffect(() => () => abortRef.current?.abort(), []); // abort if the tab is closed

    const run = useCallback(async () => {
        if (running || goal.trim().length < 3) return;
        setEvents([]);
        setError(null);
        setRunning(true);
        const ctrl = new AbortController();
        abortRef.current = ctrl;

        try {
            const res = await fetch(`${apiBase}/agent/run`, {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ goal: goal.trim() }),
                signal: ctrl.signal,
            });
            if (!res.ok || !res.body) {
                let detail = `HTTP ${res.status}`;
                try {
                    const j = await res.json();
                    if (j?.detail) detail = typeof j.detail === 'string' ? j.detail : JSON.stringify(j.detail);
                } catch {
                    /* keep the status text */
                }
                throw new Error(detail);
            }

            // Read the SSE stream: events are separated by a blank line, each "data: {json}"
            const reader = res.body.getReader();
            const decoder = new TextDecoder();
            let buffer = '';
            for (; ;) {
                const { value, done } = await reader.read();
                if (done) break;
                buffer += decoder.decode(value, { stream: true });
                const chunks = buffer.split('\n\n');
                buffer = chunks.pop() ?? '';
                for (const chunk of chunks) {
                    const line = chunk.split('\n').find((l) => l.startsWith('data: '));
                    if (!line) continue; // keep-alive comment
                    const ev = JSON.parse(line.slice(6)) as AgentEvent;
                    if (ev.type === 'error') setError(ev.message);
                    else setEvents((prev) => [...prev, ev]);
                }
            }
        } catch (err) {
            if ((err as Error).name !== 'AbortError') {
                setError((err as Error).message || 'Could not reach the backend.');
            }
        } finally {
            setRunning(false);
            abortRef.current = null;
        }
    }, [apiBase, goal, running]);

    const done = events.find((e): e is Extract<AgentEvent, { type: 'done' }> => e.type === 'done');
    const notReady = status !== null && !status.configured;

    return (
        <main className="flex-1 max-w-7xl w-full mx-auto p-6 grid grid-cols-1 lg:grid-cols-12 gap-6">
            {/* LEFT: goal + controls */}
            <section className="lg:col-span-4 space-y-5">
                <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-4">
                    <div className="flex items-center gap-2 text-sm font-semibold text-cyan-400">
                        <Bot className="w-4 h-4" /> Gemini Model Agent
                    </div>
                    <p className="text-xs text-slate-400">
                        Give the agent a goal. It chooses and runs our own trained models (diffusion, GANs,
                        autoencoders, VAE, CycleGAN, autoregressive), rates every image for transparency, and
                        uses XAI to decide what to try next.
                    </p>

                    <textarea
                        value={goal}
                        onChange={(e) => setGoal(e.target.value)}
                        rows={4}
                        maxLength={500}
                        disabled={running}
                        className="w-full bg-slate-950 border border-slate-700 rounded-lg p-3 text-sm text-slate-100 focus:outline-none focus:border-cyan-500 disabled:opacity-60"
                        placeholder="e.g. compare every available model on a glass bottle"
                    />

                    <div className="flex flex-col gap-1.5">
                        {EXAMPLES.map((ex) => (
                            <button
                                key={ex}
                                type="button"
                                disabled={running}
                                onClick={() => setGoal(ex)}
                                className="text-left text-[11px] px-2 py-1.5 rounded-md border border-slate-700 text-slate-300 hover:border-cyan-500 hover:text-white transition disabled:opacity-50"
                            >
                                {ex}
                            </button>
                        ))}
                    </div>

                    {running ? (
                        <button
                            onClick={stop}
                            className="w-full py-2.5 rounded-lg bg-rose-500 text-white font-semibold text-sm flex items-center justify-center gap-2 hover:bg-rose-400 transition"
                        >
                            <Square className="w-4 h-4" /> Stop
                        </button>
                    ) : (
                        <button
                            onClick={run}
                            disabled={goal.trim().length < 3 || notReady}
                            className="w-full py-2.5 rounded-lg bg-cyan-500 text-slate-950 font-semibold text-sm flex items-center justify-center gap-2 hover:bg-cyan-400 transition disabled:opacity-50 disabled:cursor-not-allowed"
                        >
                            <Play className="w-4 h-4" /> Run agent
                        </button>
                    )}

                    {notReady && (
                        <div className="text-xs text-amber-300 bg-amber-500/10 border border-amber-500/30 rounded-lg p-3">
                            Set <code>GEMINI_API_KEY</code> and <code>GEMINI_MODEL</code> in the backend
                            environment, then restart uvicorn.
                        </div>
                    )}
                    {status?.model && <p className="text-[11px] text-slate-500">Gemini model: {status.model}</p>}
                </div>

                {/* Which of our models the agent can actually use right now */}
                {backendModels.length > 0 && (
                    <div className="bg-slate-900 border border-slate-800 rounded-xl p-5 space-y-3">
                        <div className="text-sm font-semibold text-cyan-400">Models the agent can use</div>
                        <div className="flex flex-wrap gap-1.5">
                            {backendModels.map((m) => {
                                const ok = m.status === 'ready' || m.status === 'pending';
                                return (
                                    <span
                                        key={m.frontend_id}
                                        title={ok ? 'weights found' : 'weights missing or failed to load'}
                                        className={`text-[11px] px-2 py-0.5 rounded-md border ${ok
                                            ? 'border-emerald-500/40 text-emerald-300 bg-emerald-500/10'
                                            : 'border-slate-700 text-slate-500 line-through'
                                            }`}
                                    >
                                        {m.frontend_id}
                                    </span>
                                );
                            })}
                        </div>
                    </div>
                )}
            </section>

            {/* RIGHT: live timeline + result */}
            <section className="lg:col-span-8 space-y-4">
                {error && (
                    <div className="bg-rose-500/10 border border-rose-500/40 text-rose-200 px-4 py-3 rounded-xl text-xs flex items-start gap-2">
                        <AlertCircle className="w-4 h-4 text-rose-400 shrink-0 mt-0.5" />
                        <span>{error}</span>
                    </div>
                )}

                {done && (
                    <div className="bg-slate-900 border border-emerald-500/40 rounded-xl p-5 space-y-4">
                        <div className="flex items-center gap-2 text-sm font-semibold text-emerald-400">
                            <CheckCircle2 className="w-4 h-4" /> Best result: {done.best_image_id ?? 'n/a'}
                            {done.best_model_id && (
                                <span className="text-xs font-mono text-slate-300">({done.best_model_id})</span>
                            )}
                        </div>
                        {done.image && (
                            <img
                                src={done.image}
                                alt="Best generated image"
                                className="w-full max-w-md rounded-lg border border-slate-700"
                            />
                        )}
                        {done.final_prompt && (
                            <p className="text-xs text-slate-300">
                                <span className="text-slate-500">Final prompt: </span>
                                {done.final_prompt}
                            </p>
                        )}
                        <p className="text-sm text-slate-200 whitespace-pre-wrap">{done.summary}</p>

                        {done.gallery && done.gallery.length > 1 && (
                            <div className="space-y-2">
                                <div className="text-xs text-slate-500">All images from this run</div>
                                <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                                    {done.gallery.map((g) => (
                                        <div
                                            key={g.image_id}
                                            className={`rounded-lg border p-1.5 space-y-1 ${g.image_id === done.best_image_id
                                                ? 'border-emerald-500/60'
                                                : 'border-slate-700'
                                                }`}
                                        >
                                            <img src={g.image} alt={g.image_id} className="w-full rounded-md" />
                                            <div className="flex items-center justify-between text-[10px] text-slate-400 px-0.5">
                                                <span className="font-mono truncate">{g.model_id}</span>
                                                <span>{g.average ?? '-'}</span>
                                            </div>
                                        </div>
                                    ))}
                                </div>
                            </div>
                        )}
                    </div>
                )}

                {events.length === 0 && !running && !error && (
                    <div className="bg-slate-900 border border-dashed border-slate-700 rounded-xl p-10 text-center text-sm text-slate-500">
                        <Sparkles className="w-5 h-5 mx-auto mb-2 text-slate-600" />
                        The agent's steps will appear here.
                    </div>
                )}

                {events
                    .filter((e) => e.type !== 'done')
                    .map((ev, i) => (
                        <StepCard key={i} ev={ev} />
                    ))}

                {running && (
                    <div className="flex items-center gap-3 text-xs text-slate-400 px-1">
                        <div className="w-4 h-4 rounded-full border-2 border-cyan-500 border-t-transparent animate-spin" />
                        Agent is working (image generation can take a while)...
                    </div>
                )}
                <div ref={bottomRef} />
            </section>
        </main>
    );
}

function StepCard({ ev }: { ev: AgentEvent }) {
    if (ev.type === 'thought') {
        return (
            <div className="bg-slate-900/60 border border-slate-800 rounded-xl px-4 py-3 text-sm text-slate-300 whitespace-pre-wrap">
                <span className="text-[11px] uppercase tracking-wide text-cyan-400 mr-2">Agent</span>
                {ev.text}
            </div>
        );
    }
    if (ev.type !== 'step') return null;

    const failed = typeof ev.result?.error === 'string';
    const modelId = ev.model_id ?? (typeof ev.args?.model_id === 'string' ? ev.args.model_id : null);

    return (
        <div
            className={`bg-slate-900 border rounded-xl p-4 space-y-3 ${failed ? 'border-rose-500/40' : 'border-slate-800'
                }`}
        >
            <div className="flex items-center justify-between gap-2">
                <span className="text-xs font-semibold text-cyan-400 font-mono">{ev.name}</span>
                <span className="flex items-center gap-2 text-[11px] text-slate-500">
                    {modelId && (
                        <span className="px-1.5 py-0.5 rounded bg-slate-800 text-slate-300 font-mono">{modelId}</span>
                    )}
                    {ev.image_id}
                </span>
            </div>

            {failed && <p className="text-xs text-rose-300">{String(ev.result.error)}</p>}

            {ev.name === 'list_models' && !failed && (
                <ModelTable rows={(ev.result.models ?? []) as ModelRow[]} />
            )}

            {ev.name === 'generate_with_model' && !failed && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                    {ev.image && (
                        <img src={ev.image} alt={ev.image_id} className="w-full rounded-lg border border-slate-700" />
                    )}
                    <dl className="text-xs space-y-1.5 text-slate-300">
                        {ev.prompt && (
                            <div>
                                <dt className="text-slate-500">Prompt</dt>
                                <dd>{ev.prompt}</dd>
                            </div>
                        )}
                        <div className="flex flex-wrap gap-4">
                            <div>
                                <dt className="text-slate-500">Seed</dt>
                                <dd>{String(ev.seed ?? 42)}</dd>
                            </div>
                            {ev.guidance_scale != null && (
                                <div>
                                    <dt className="text-slate-500">Guidance</dt>
                                    <dd>{ev.guidance_scale}</dd>
                                </div>
                            )}
                            {typeof ev.result.size === 'string' && (
                                <div>
                                    <dt className="text-slate-500">Size</dt>
                                    <dd>{ev.result.size}</dd>
                                </div>
                            )}
                        </div>
                        {typeof ev.args.source_image_id === 'string' && (
                            <div>
                                <dt className="text-slate-500">Input image</dt>
                                <dd>{ev.args.source_image_id}</dd>
                            </div>
                        )}
                    </dl>
                </div>
            )}

            {ev.name === 'rate_image' && ev.scores && (
                <div className="space-y-2">
                    {Object.entries(ev.scores).map(([k, v]) => (
                        <div key={k} className="flex items-center gap-3 text-xs">
                            <span className="w-24 text-slate-400 capitalize">{k}</span>
                            <div className="flex-1 h-2 bg-slate-800 rounded-full overflow-hidden">
                                <div
                                    className={`h-full ${v >= 4 ? 'bg-emerald-500' : v >= 3 ? 'bg-amber-400' : 'bg-rose-500'}`}
                                    style={{ width: `${(v / 5) * 100}%` }}
                                />
                            </div>
                            <span className="w-4 text-right text-slate-300">{v}</span>
                        </div>
                    ))}
                    <div className="flex items-center justify-between text-xs pt-1">
                        <span className="text-slate-300">
                            Average <b>{ev.average}</b>
                        </span>
                        <span
                            className={`px-2 py-0.5 rounded-md font-semibold ${ev.verdict === 'pass'
                                ? 'bg-emerald-500/15 text-emerald-300'
                                : 'bg-amber-500/15 text-amber-300'
                                }`}
                        >
                            {ev.verdict}
                        </span>
                    </div>
                    {ev.notes && <p className="text-xs text-slate-400">{ev.notes}</p>}
                </div>
            )}

            {ev.name === 'explain_model' && !failed && (
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 text-xs text-slate-300">
                    {ev.heatmap && (
                        <div className="space-y-1">
                            <img
                                src={ev.heatmap}
                                alt="XAI heatmap"
                                className="w-full rounded-lg border border-slate-700 bg-slate-800"
                            />
                            <p className="text-[10px] text-slate-500">Heat map (red = strongest influence)</p>
                        </div>
                    )}
                    <div className="space-y-2">
                        <p>
                            <b>{String(ev.result.xai_method ?? ev.args.xai_method)}</b>: {String(ev.result.summary ?? '')}
                        </p>
                        <Bars values={(ev.result.scores ?? {}) as Record<string, number>} />
                    </div>
                </div>
            )}
        </div>
    );
}

function ModelTable({ rows }: { rows: ModelRow[] }) {
    if (rows.length === 0) return null;
    return (
        <div className="overflow-x-auto">
            <table className="w-full text-xs text-left">
                <thead className="text-slate-500">
                    <tr>
                        <th className="py-1 pr-3 font-normal">Model</th>
                        <th className="py-1 pr-3 font-normal">Family</th>
                        <th className="py-1 pr-3 font-normal">Inputs</th>
                        <th className="py-1 font-normal">Weights</th>
                    </tr>
                </thead>
                <tbody className="text-slate-300">
                    {rows.map((m) => (
                        <tr key={m.model_id} className="border-t border-slate-800">
                            <td className="py-1 pr-3 font-mono">{m.model_id}</td>
                            <td className="py-1 pr-3">{m.family}</td>
                            <td className="py-1 pr-3 text-slate-400">{m.inputs}</td>
                            <td className={`py-1 ${m.available ? 'text-emerald-400' : 'text-rose-400'}`}>
                                {m.available ? 'ready' : 'missing'}
                            </td>
                        </tr>
                    ))}
                </tbody>
            </table>
        </div>
    );
}

function Bars({ values }: { values: Record<string, number> }) {
    const rows = Object.entries(values);
    if (rows.length === 0) return null;
    return (
        <div className="space-y-1.5">
            {rows.map(([label, v]) => (
                <div key={label} className="flex items-center gap-3">
                    <span className="w-24 truncate text-slate-400">{label}</span>
                    <div className="flex-1 h-2 bg-slate-800 rounded-full overflow-hidden">
                        <div className="h-full bg-cyan-500" style={{ width: `${Math.max(0, Math.min(1, v)) * 100}%` }} />
                    </div>
                    <span className="w-10 text-right text-slate-300">{v.toFixed(2)}</span>
                </div>
            ))}
        </div>
    );
}