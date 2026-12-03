import { useEffect, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { formatBytes } from "@/lib/format";
import { scopeApi } from "./api";
import { AttentionView } from "./AttentionView";
import { Composer } from "./Composer";
import { Inspector } from "./Inspector";
import { Lanes } from "./Lanes";
import { LensGrid } from "./LensGrid";
import { ModelPicker, useLiveStatus, useLoadModel } from "./ModelPicker";
import { getScope, resetSession, selectModel, setPlayhead, setScope, useScope, type StageView } from "./store";
import { TokenText } from "./TokenText";
import { Tower } from "./Tower";

const VIEWS: Array<{ id: StageView; label: string }> = [
  { id: "tower", label: "Model" },
  { id: "lens", label: "Lens" },
  { id: "attention", label: "Attention" },
];

/** Play the playhead across the trace at reading pace. */
function usePlayback() {
  const playing = useScope((s) => s.playing);
  useEffect(() => {
    if (!playing) return;
    const timer = window.setInterval(() => {
      const s = getScope();
      const length = s.trace?.tokens.length ?? 0;
      if (s.playhead >= length - 1) setScope({ playing: false });
      else setPlayhead(s.playhead + 1);
    }, 340);
    return () => window.clearInterval(timer);
  }, [playing]);
}

function useKeys(enabled: boolean) {
  useEffect(() => {
    if (!enabled) return;
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      if (target.tagName === "TEXTAREA" || target.tagName === "INPUT" || target.tagName === "SELECT") return;
      const s = getScope();
      if (event.key === "ArrowRight") setPlayhead(s.playhead + 1);
      else if (event.key === "ArrowLeft") setPlayhead(s.playhead - 1);
      else if (event.key === " ") {
        event.preventDefault();
        const length = s.trace?.tokens.length ?? 0;
        if (!s.playing && s.playhead >= length - 1) setPlayhead(0);
        setScope({ playing: !s.playing });
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [enabled]);
}

export function ScopePage() {
  const status = useLiveStatus();
  const modelPath = useScope((s) => s.modelPath);
  const view = useScope((s) => s.view);
  const trace = useScope((s) => s.trace);
  const baseline = useScope((s) => s.baseline);
  const playing = useScope((s) => s.playing);
  const error = useScope((s) => s.error);
  const pinnedCount = useScope((s) => s.pinned.length);
  const [picking, setPicking] = useState(false);
  // Stage mode hides the panels for watching or presenting.
  const [stage, setStage] = useState(false);
  const load = useLoadModel();
  const live = status.data;

  // Follow the loaded model when nothing is selected, and reset traces when it changes.
  const loadedId = live?.state === "ready" ? live.model?.model_id ?? null : null;
  const previous = useRef<string | null | undefined>(undefined);
  useEffect(() => {
    if (previous.current !== undefined && previous.current !== loadedId) resetSession();
    previous.current = loadedId;
    if (!getScope().modelPath && live?.target?.path) selectModel(live.target.path);
  }, [loadedId, live?.target?.path]);

  const description = useQuery({
    queryKey: ["describe", modelPath],
    queryFn: () => scopeApi.describe(modelPath!),
    enabled: !!modelPath,
    staleTime: Infinity,
    retry: false,
  });
  const entry = useQuery({ queryKey: ["models"], queryFn: scopeApi.models, staleTime: 60_000 }).data?.models.find((m) => m.path === modelPath);

  const isLive = !!modelPath && live?.state === "ready" && live.target?.path === modelPath && !!live.model;
  const isLoading = !!modelPath && live?.state === "loading" && live.target?.path === modelPath;
  usePlayback();
  useKeys(isLive);
  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      const target = event.target as HTMLElement;
      if (target.tagName === "TEXTAREA" || target.tagName === "INPUT" || event.metaKey || event.ctrlKey) return;
      if (event.key === "f") setStage((v) => !v);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  if (!modelPath || description.error) {
    return (
      <div className="h-full overflow-auto">
        <div className="max-w-3xl mx-auto px-8 py-14 animate-rise">
          <h1 className="font-serif text-[2.6rem] leading-[1.05] tracking-[-0.02em] text-ink-50">Choose a model to look inside</h1>
          <p className="mt-3 max-w-xl text-[0.95rem] leading-relaxed text-ink-400">
            Open any checkpoint on this machine to see its structure. Load one to run text through it and watch its neurons.
          </p>
          {description.error ? <p className="mt-4 text-sm text-status-fail">{(description.error as Error).message}</p> : null}
          <div className="mt-8 border-y border-ink-800">
            <ModelPicker status={live} />
          </div>
        </div>
      </div>
    );
  }

  const name = (entry?.id ?? description.data?.id ?? "").split("/").pop();
  const layers = description.data?.stack?.count ?? description.data?.dims.n_layers ?? 0;

  return (
    <div className={clsx("h-full grid grid-rows-[auto_minmax(0,1fr)_auto]", stage ? "grid-cols-[minmax(0,1fr)]" : "grid-cols-[minmax(0,1fr)_21.5rem]")}>
      {/* header */}
      <div className={clsx("relative flex items-center gap-4 h-11 px-5 border-b border-ink-800", !stage && "col-span-2")}>
        <button type="button" onClick={() => setPicking((v) => !v)} className="flex items-baseline gap-2 group" aria-expanded={picking}>
          <span className="font-serif text-[1.22rem] leading-none text-ink-50">{name}</span>
          <span className="text-[0.7rem] text-ink-500 group-hover:text-ink-50 transition-colors">change ▾</span>
        </button>
        {isLive && live?.model ? (
          <span className="flex items-center gap-2 text-[0.74rem] text-ink-400">
            <span className="dot bg-status-ok" />
            <span className="num">{live.model.device} · {live.model.dtype}</span>
            {live.memory.device_bytes ? <span className="num text-ink-500">{formatBytes(live.memory.device_bytes)}</span> : null}
          </span>
        ) : isLoading ? (
          <span className="flex items-center gap-2 text-[0.74rem] text-ink-300">
            <span className="dot bg-live animate-breathe" />
            Loading weights<span className="num text-ink-500">{Math.round(live?.elapsed_seconds ?? 0)}s{live?.target?.size_bytes ? ` · ${formatBytes(live.target.size_bytes)}` : ""}</span>
          </span>
        ) : entry?.loadable ? (
          <button type="button" className="btn-solid" disabled={live?.state === "loading"} onClick={() => void load(modelPath).catch((e: Error) => setScope({ error: e.message }))}>
            Load to run text
          </button>
        ) : (
          <span className="text-[0.74rem] text-ink-500">{entry?.reason ?? "Structure only"}</span>
        )}
        {live?.state === "error" && live.target?.path === modelPath ? <span className="text-[0.74rem] text-status-fail truncate">{live.error}</span> : null}
        <div className="ml-auto flex items-center gap-3">
          {isLive && trace ? (
            <button type="button" className="btn" onClick={() => {
              const s = getScope();
              if (!s.playing && s.playhead >= (s.trace?.tokens.length ?? 0) - 1) setPlayhead(0);
              setScope({ playing: !s.playing });
            }} title="Play the tokens through the model (space)">
              {playing ? "Pause" : "Play"}
            </button>
          ) : null}
          <button type="button" className="btn" aria-pressed={stage} onClick={() => setStage((v) => !v)} title="Hide the panels (f)">
            {stage ? "Show panels" : "Stage"}
          </button>
          <div className="seg" role="group" aria-label="Stage view">
            {VIEWS.map((v) => (
              <button key={v.id} type="button" aria-pressed={view === v.id} disabled={v.id !== "tower" && !isLive} className="disabled:opacity-35" onClick={() => setScope({ view: v.id })}>
                {v.label}
              </button>
            ))}
          </div>
        </div>
        {picking ? (
          <>
            <div className="fixed inset-0 z-20" onClick={() => setPicking(false)} />
            <div className="absolute left-4 top-[2.6rem] z-30 w-[30rem] bg-ink-900 border border-ink-700 rounded-[4px] shadow-lift animate-rise">
              <ModelPicker status={live} onDone={() => setPicking(false)} compact />
            </div>
          </>
        ) : null}
      </div>

      {/* stage */}
      <div className="relative min-h-0 overflow-hidden">
        {description.data ? (
          view === "tower" || !isLive ? (
            <Tower key={description.data.path} description={description.data} live={isLive} />
          ) : view === "lens" ? (
            <LensGrid />
          ) : (
            <AttentionView layers={layers} />
          )
        ) : (
          <div className="absolute inset-0 grid place-items-center text-sm text-ink-500">Reading the checkpoint…</div>
        )}
      </div>

      {/* inspector */}
      {stage ? null : <div className="row-span-2 min-h-0">{description.data ? <Inspector description={description.data} model={isLive ? live!.model : null} /> : null}</div>}

      {/* text */}
      <div className={clsx("min-h-0 border-t border-ink-800 flex flex-col", isLive ? (stage ? "max-h-[30vh]" : "max-h-[46vh]") : "")}>
        {isLive && live?.model ? (
          <>
            {stage ? <div className="h-3" /> : <Composer model={live.model} />}
            {error ? <div className="px-5 pb-2 text-[0.8rem] text-status-fail">{error}</div> : null}
            <div className="min-h-0 overflow-y-auto">
              {trace ? (
                <div className={clsx("px-5 pb-4 grid gap-6", baseline ? "grid-cols-2" : "grid-cols-1")}>
                  <div>
                    {baseline ? <div className="label mb-1">Steered</div> : null}
                    <TokenText trace={trace} />
                    <div className="mt-1.5 text-[0.7rem] text-ink-500 num">
                      {trace.tokens.length} tokens
                      {trace.tokensPerSecond ? ` · ${trace.tokensPerSecond.toFixed(1)} tok/s` : ""}
                      {trace.info.finish_reason && !trace.streaming && trace.info.finish_reason !== "prompt" ? ` · ${trace.info.finish_reason}` : ""}
                      {pinnedCount === 0 && !stage ? <span className="font-sans"> · hover a token, then pick neurons on the right or in an open sheet</span> : null}
                    </div>
                  </div>
                  {baseline ? (
                    <div>
                      <div className="label mb-1">Baseline</div>
                      <TokenText trace={baseline} muted />
                    </div>
                  ) : null}
                </div>
              ) : null}
              {stage ? null : <Lanes />}
            </div>
          </>
        ) : (
          <div className="px-5 py-3 text-[0.8rem] text-ink-500">
            {isLoading ? "The model is loading. The structure above comes from the checkpoint on disk." : "This view reads the checkpoint on disk. No weights are in memory."}
          </div>
        )}
      </div>
    </div>
  );
}
