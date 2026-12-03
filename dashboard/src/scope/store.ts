import { useSyncExternalStore } from "react";
import { scopeApi, type TracePayload } from "./api";
import type { EditSpec, Summary, TopResult, TraceData } from "./types";
import { neuronKey, parseKey } from "./types";

export type StageView = "tower" | "lens" | "attention";

export interface NeuronEditState {
  mode: EditSpec["mode"];
  value: number;
  on: boolean;
}

export interface ScopeState {
  /** Checkpoint path shown in the atlas. */
  modelPath: string | null;
  prompt: string;
  chat: boolean;
  maxNew: number;
  temperature: number;
  trace: TraceData | null;
  /** Unedited generation kept beside a steered one. */
  baseline: TraceData | null;
  baselineSignature: string | null;
  playhead: number;
  /** Token positions used for neuron discovery. Empty means the playhead. */
  selection: number[];
  playing: boolean;
  pinned: string[];
  focus: string | null;
  /** series[traceId][neuronKey] = activation per token. */
  series: Record<string, Record<string, number[]>>;
  edits: Record<string, NeuronEditState>;
  layer: number | null;
  /** Attention weights of one layer for the current trace: [heads, tokens, tokens]. */
  attention: { traceId: string; layer: number; heads: number; tokens: number; data: Uint8Array } | null;
  /** Head whose attention from the playhead token colors the text. */
  head: number | null;
  view: StageView;
  busy: "idle" | "tracing" | "generating";
  error: string | null;
  discovery: { mode: TopResult["mode"]; result: TopResult | null; loading: boolean; error: string | null };
}

const stored = <T,>(key: string, fallback: T): T => {
  try {
    const raw = localStorage.getItem(key);
    return raw === null ? fallback : (JSON.parse(raw) as T);
  } catch {
    return fallback;
  }
};
const remember = (key: string, value: unknown) => {
  try {
    localStorage.setItem(key, JSON.stringify(value));
  } catch {
    /* storage can be unavailable */
  }
};

let state: ScopeState = {
  modelPath: stored<string | null>("xenon-scope-model", null),
  prompt: stored("xenon-scope-prompt", "The Eiffel Tower is located in the city of"),
  chat: false,
  maxNew: 48,
  temperature: 0,
  trace: null,
  baseline: null,
  baselineSignature: null,
  playhead: 0,
  selection: [],
  playing: false,
  pinned: [],
  focus: null,
  series: {},
  edits: {},
  layer: null,
  attention: null,
  head: null,
  view: "tower",
  busy: "idle",
  error: null,
  discovery: { mode: "active", result: null, loading: false, error: null },
};

const listeners = new Set<() => void>();

export const getScope = () => state;

export function setScope(patch: Partial<ScopeState> | ((s: ScopeState) => Partial<ScopeState>)): void {
  const next = typeof patch === "function" ? patch(state) : patch;
  state = { ...state, ...next };
  listeners.forEach((fn) => fn());
}

export function useScope<T>(selector: (s: ScopeState) => T): T {
  return useSyncExternalStore(
    (fn) => {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    () => selector(state),
  );
}

// ----- traces ---------------------------------------------------------------

function traceFrom(payload: { info: TracePayload["info"]; summary: Summary; scales?: number[] }, streaming: boolean): TraceData {
  const s = payload.summary;
  return {
    id: payload.info.trace_id,
    info: payload.info,
    tokens: [...s.tokens],
    nPrompt: s.n_prompt,
    residNorm: s.resid_norm.map((row) => [...row]),
    attnNorm: s.attn_norm.map((row) => [...row]),
    mlpNorm: s.mlp_norm.map((row) => [...row]),
    lensIds: s.lens_ids.map((row) => [...row]),
    lensProbs: s.lens_probs.map((row) => [...row]),
    lensEntropy: s.lens_entropy.map((row) => [...row]),
    vocabulary: { ...s.vocabulary },
    scales: payload.scales ?? null,
    streaming,
    tokensPerSecond: null,
  };
}

/** Append token columns in place and return a new object identity for React. */
function appended(trace: TraceData, s: Summary): TraceData {
  trace.tokens.push(...s.tokens);
  const extend = <T,>(rows: T[][], more: T[][]) => rows.forEach((row, i) => row.push(...more[i]));
  extend(trace.residNorm, s.resid_norm);
  extend(trace.attnNorm, s.attn_norm);
  extend(trace.mlpNorm, s.mlp_norm);
  extend(trace.lensIds, s.lens_ids);
  extend(trace.lensProbs, s.lens_probs);
  extend(trace.lensEntropy, s.lens_entropy);
  Object.assign(trace.vocabulary, s.vocabulary);
  return { ...trace };
}

// ----- frames ---------------------------------------------------------------

const frames = new Map<string, Float32Array>();
const pendingFrames = new Map<string, Promise<Float32Array>>();
const FRAME_BYTES_BUDGET = 96 * 1024 * 1024;

/** MLP activations at one token: [layers * d_mlp]. Cached with a byte budget. */
export function getFrame(traceId: string, token: number): Promise<Float32Array> {
  const key = `${traceId}:${token}`;
  const hit = frames.get(key);
  if (hit) {
    frames.delete(key);
    frames.set(key, hit);
    return Promise.resolve(hit);
  }
  const pending = pendingFrames.get(key);
  if (pending) return pending;
  const request = scopeApi
    .frame(traceId, token)
    .then((frame) => {
      frames.set(key, frame);
      let total = 0;
      for (const f of frames.values()) total += f.byteLength;
      for (const k of frames.keys()) {
        if (total <= FRAME_BYTES_BUDGET || frames.size <= 2) break;
        total -= frames.get(k)!.byteLength;
        frames.delete(k);
      }
      return frame;
    })
    .finally(() => pendingFrames.delete(key));
  pendingFrames.set(key, request);
  return request;
}

export const cachedFrame = (traceId: string, token: number) => frames.get(`${traceId}:${token}`) ?? null;

// ----- actions --------------------------------------------------------------

let controller: AbortController | null = null;
const message = (error: unknown) => (error instanceof Error ? error.message : String(error));

export function selectModel(path: string | null): void {
  remember("xenon-scope-model", path);
  setScope({ modelPath: path, layer: null });
}

export function setPrompt(prompt: string): void {
  remember("xenon-scope-prompt", prompt);
  setScope({ prompt });
}

/** Forget traces and neuron state. Call when the loaded model changes. */
export function resetSession(): void {
  frames.clear();
  setScope({
    trace: null, baseline: null, baselineSignature: null, playhead: 0, selection: [], playing: false,
    pinned: [], focus: null, series: {}, edits: {}, error: null, busy: "idle", attention: null, head: null,
    discovery: { mode: state.discovery.mode, result: null, loading: false, error: null },
  });
}

export function activeEdits(): EditSpec[] {
  return Object.entries(state.edits)
    .filter(([, e]) => e.on && Number.isFinite(e.value))
    .map(([key, e]) => ({ ...parseKey(key), mode: e.mode, value: e.value }));
}

async function loadSeries(traceId: string, keys: string[]): Promise<void> {
  if (!keys.length) return;
  try {
    const { series } = await scopeApi.neurons(traceId, keys);
    setScope((s) => ({ series: { ...s.series, [traceId]: { ...(s.series[traceId] ?? {}), ...series } } }));
  } catch {
    /* the trace may have been evicted; lanes show as empty */
  }
}

export async function runTrace(): Promise<void> {
  if (!state.prompt.trim() || state.busy !== "idle") return;
  setScope({ busy: "tracing", error: null, playing: false });
  try {
    const payload = await scopeApi.trace({ text: state.prompt, chat: state.chat, edits: activeEdits() });
    const trace = traceFrom(payload, false);
    setScope({
      trace, baseline: null, baselineSignature: null, playhead: trace.tokens.length - 1, selection: [],
      discovery: { ...state.discovery, result: null, error: null },
    });
    await loadSeries(trace.id, state.pinned);
  } catch (error) {
    setScope({ error: message(error) });
  } finally {
    setScope({ busy: "idle" });
  }
}

async function stream(edits: EditSpec[]): Promise<TraceData> {
  const s = state;
  let current: TraceData | null = null;
  let failure: string | null = null;
  controller = new AbortController();
  await scopeApi.generate(
    { text: s.prompt, chat: s.chat, edits, max_new_tokens: s.maxNew, temperature: s.temperature, seed: 0, watch: s.pinned },
    (event) => {
      if (event.type === "start") {
        current = traceFrom(event, true);
        setScope({ trace: current, playhead: current.tokens.length - 1, selection: [] });
        void loadSeries(current.id, state.pinned);
      } else if (event.type === "token" && current) {
        current = appended(current, event.summary);
        const id = current.id;
        setScope((prev) => {
          const existing = prev.series[id] ?? {};
          const updated: Record<string, number[]> = { ...existing };
          for (const [key, value] of Object.entries(event.watch)) {
            // The prompt series arrives separately; only extend a series that is already aligned.
            if (updated[key] && updated[key].length === event.index) updated[key] = [...updated[key], value];
          }
          return { trace: current, playhead: event.index, series: { ...prev.series, [id]: updated } };
        });
      } else if (event.type === "end" && current) {
        current = { ...current, info: event.info, scales: event.scales, streaming: false, tokensPerSecond: event.tokens_per_second };
        setScope({ trace: current });
      } else if (event.type === "error") {
        failure = event.detail;
      }
    },
    controller.signal,
  );
  if (failure) throw new Error(failure);
  if (!current) throw new Error("The stream ended before it started.");
  const done = current as TraceData;
  // Pinned series can lag the stream; fetch the complete rows once at the end.
  await loadSeries(done.id, state.pinned);
  return done.streaming ? { ...done, streaming: false } : done;
}

export async function runGenerate(): Promise<void> {
  if (!state.prompt.trim() || state.busy !== "idle") return;
  const edits = activeEdits();
  setScope({ busy: "generating", error: null, playing: false, discovery: { ...state.discovery, result: null, error: null } });
  try {
    if (edits.length) {
      const signature = JSON.stringify([state.prompt, state.chat, state.maxNew, state.temperature]);
      if (!state.baseline || state.baselineSignature !== signature) {
        const baseline = await stream([]);
        setScope({ baseline, baselineSignature: signature });
      }
      await stream(edits);
    } else {
      setScope({ baseline: null, baselineSignature: null });
      await stream([]);
    }
  } catch (error) {
    if ((error as { name?: string })?.name !== "AbortError") setScope({ error: message(error) });
  } finally {
    controller = null;
    setScope((s) => ({ busy: "idle", trace: s.trace ? { ...s.trace, streaming: false } : null }));
  }
}

export function stop(): void {
  void scopeApi.cancel().catch(() => undefined);
}

export function pin(layer: number, unit: number, focus = true): void {
  const key = neuronKey(layer, unit);
  if (!state.pinned.includes(key)) {
    setScope({ pinned: [...state.pinned, key] });
    if (state.trace) void loadSeries(state.trace.id, [key]);
    if (state.baseline) void loadSeries(state.baseline.id, [key]);
  }
  if (focus) setScope({ focus: key });
}

export function unpin(key: string): void {
  const edits = { ...state.edits };
  delete edits[key];
  const pinned = state.pinned.filter((k) => k !== key);
  setScope({ pinned, edits, focus: state.focus === key ? (pinned[pinned.length - 1] ?? null) : state.focus });
}

export function setEdit(key: string, edit: NeuronEditState | null): void {
  const edits = { ...state.edits };
  if (edit) edits[key] = edit;
  else delete edits[key];
  setScope({ edits });
}

export function setPlayhead(token: number): void {
  const length = state.trace?.tokens.length ?? 0;
  if (!length) return;
  setScope({ playhead: Math.max(0, Math.min(length - 1, token)) });
}

export function toggleSelection(token: number, additive: boolean): void {
  if (!additive) {
    setScope({ selection: state.selection.length === 1 && state.selection[0] === token ? [] : [token], playhead: token });
    return;
  }
  const has = state.selection.includes(token);
  setScope({ selection: has ? state.selection.filter((t) => t !== token) : [...state.selection, token].sort((a, b) => a - b) });
}

export const discoveryPositions = (s: ScopeState) => (s.selection.length ? s.selection : [s.playhead]);

let discoveryTicket = 0;

export async function discover(mode?: TopResult["mode"]): Promise<void> {
  const trace = state.trace;
  const chosen = mode ?? state.discovery.mode;
  if (!trace || trace.streaming) {
    setScope({ discovery: { ...state.discovery, mode: chosen } });
    return;
  }
  const ticket = ++discoveryTicket;
  setScope({ discovery: { mode: chosen, result: state.discovery.result, loading: true, error: null } });
  try {
    const result = await scopeApi.top(trace.id, { positions: discoveryPositions(state), mode: chosen, k: 30, layer: state.layer });
    if (ticket === discoveryTicket) setScope({ discovery: { mode: chosen, result, loading: false, error: null } });
  } catch (error) {
    if (ticket === discoveryTicket) setScope({ discovery: { mode: chosen, result: null, loading: false, error: message(error) } });
  }
}

let attentionTicket = 0;

/** Load attention weights for a layer of the current trace. */
export async function loadAttention(layer: number): Promise<void> {
  const trace = state.trace;
  if (!trace || trace.streaming) return;
  if (state.attention && state.attention.traceId === trace.id && state.attention.layer === layer) return;
  const ticket = ++attentionTicket;
  try {
    const { shape, data } = await scopeApi.attention(trace.id, layer);
    if (ticket === attentionTicket) setScope({ attention: { traceId: trace.id, layer, heads: shape[0], tokens: shape[1], data }, error: null });
  } catch (error) {
    if (ticket === attentionTicket) setScope({ attention: null, head: null, error: message(error) });
  }
}
