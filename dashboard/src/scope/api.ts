import { ApiError } from "@/lib/api";
import type {
  EditSpec, GenerateEvent, LiveStatus, ModelDescription, ModelEntry, NeuronProfile, Summary, TopResult,
  TraceInfo, WeightPreview,
} from "./types";

async function json<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(path, {
    ...init,
    headers: { accept: "application/json", ...(init?.body ? { "content-type": "application/json" } : {}) },
  });
  if (!res.ok) throw new ApiError(await detail(res), res.status, path);
  return (await res.json()) as T;
}

async function detail(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body?.detail === "string") return body.detail;
    if (Array.isArray(body?.detail)) return body.detail.map((d: { msg?: string }) => d.msg).join("; ");
  } catch {
    /* fall through to the status text */
  }
  return res.statusText || `Request failed (${res.status})`;
}

const post = <T>(path: string, body?: unknown) =>
  json<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

const POW = new Float32Array(32);
for (let e = 0; e < 32; e++) POW[e] = 2 ** (e - 15);

/** Decode IEEE 754 half floats. */
export function decodeFloat16(buffer: ArrayBuffer): Float32Array {
  const half = new Uint16Array(buffer);
  const out = new Float32Array(half.length);
  for (let i = 0; i < half.length; i++) {
    const h = half[i];
    const exponent = (h >> 10) & 0x1f;
    const fraction = h & 0x3ff;
    let value: number;
    if (exponent === 0) value = 6.103515625e-5 * (fraction / 1024);
    else if (exponent === 31) value = fraction ? NaN : Infinity;
    else value = POW[exponent] * (1 + fraction / 1024);
    out[i] = h & 0x8000 ? -value : value;
  }
  return out;
}

export interface TracePayload {
  info: TraceInfo;
  summary: Summary;
  scales: number[];
}

export const scopeApi = {
  models: () => json<{ models: ModelEntry[]; roots: string[] }>("/api/models"),
  describe: (model: string) => json<ModelDescription>(`/api/models/describe?model=${encodeURIComponent(model)}`),
  weight: (model: string, tensor: string, size = 128) =>
    json<WeightPreview>(
      `/api/models/weight?model=${encodeURIComponent(model)}&tensor=${encodeURIComponent(tensor)}&size=${size}`,
    ),

  status: () => json<LiveStatus>("/api/live"),
  load: (model: string, device = "auto", dtype = "auto") => post<LiveStatus>("/api/live/load", { model, device, dtype }),
  unload: () => post<LiveStatus>("/api/live/unload"),
  cancel: () => post<{ ok: boolean }>("/api/live/cancel"),

  trace: (body: { text: string; chat: boolean; edits: EditSpec[] }) => post<TracePayload>("/api/live/trace", body),
  getTrace: (id: string) => json<TracePayload>(`/api/live/traces/${id}`),

  async frame(traceId: string, token: number, signal?: AbortSignal): Promise<Float32Array> {
    const path = `/api/live/traces/${traceId}/frame?token=${token}`;
    const res = await fetch(path, { signal });
    if (!res.ok) throw new ApiError(await detail(res), res.status, path);
    return decodeFloat16(await res.arrayBuffer());
  },

  neurons: (traceId: string, keys: string[]) =>
    json<{ length: number; series: Record<string, number[]> }>(
      `/api/live/traces/${traceId}/neurons?keys=${encodeURIComponent(keys.join(","))}`,
    ),

  top: (traceId: string, opts: { positions: number[]; mode: TopResult["mode"]; k?: number; layer?: number | null; target?: number | null }) => {
    const q = new URLSearchParams({ positions: opts.positions.join(","), mode: opts.mode, k: String(opts.k ?? 24) });
    if (opts.layer != null) q.set("layer", String(opts.layer));
    if (opts.target != null) q.set("target", String(opts.target));
    return json<TopResult>(`/api/live/traces/${traceId}/top?${q}`);
  },

  async attention(traceId: string, layer: number): Promise<{ shape: [number, number, number]; data: Uint8Array }> {
    const path = `/api/live/traces/${traceId}/attention?layer=${layer}`;
    const res = await fetch(path);
    if (!res.ok) throw new ApiError(await detail(res), res.status, path);
    const shape = (res.headers.get("x-shape") ?? "").split(",").map(Number) as [number, number, number];
    return { shape, data: new Uint8Array(await res.arrayBuffer()) };
  },

  profile: (layer: number, unit: number, k = 14) =>
    json<NeuronProfile>(`/api/live/neuron?layer=${layer}&unit=${unit}&k=${k}`),

  /** Stream a generation. Resolves when the stream ends; `onEvent` receives each event in order. */
  async generate(
    body: { text: string; chat: boolean; edits: EditSpec[]; max_new_tokens: number; temperature: number; seed?: number | null; watch: string[] },
    onEvent: (event: GenerateEvent) => void,
    signal?: AbortSignal,
  ): Promise<void> {
    const path = "/api/live/generate";
    const res = await fetch(path, {
      method: "POST",
      headers: { "content-type": "application/json", accept: "text/event-stream" },
      body: JSON.stringify(body),
      signal,
    });
    if (!res.ok || !res.body) throw new ApiError(await detail(res), res.status, path);
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let boundary: number;
      while ((boundary = buffer.indexOf("\n\n")) >= 0) {
        const chunk = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        for (const line of chunk.split("\n")) {
          if (line.startsWith("data: ")) onEvent(JSON.parse(line.slice(6)) as GenerateEvent);
        }
      }
    }
  },
};
