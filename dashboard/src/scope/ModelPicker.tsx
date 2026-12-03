import { useQuery, useQueryClient } from "@tanstack/react-query";
import clsx from "clsx";
import { formatBytes, formatCount } from "@/lib/format";
import { scopeApi } from "./api";
import { resetSession, selectModel, useScope } from "./store";
import type { LiveStatus, ModelEntry } from "./types";

/** Rough parameter count from the dimensions, for models whose weights are absent. */
const describeDims = (m: ModelEntry) =>
  [`${m.dims.n_layers} layers`, `${formatCount(m.dims.d_model)} wide`, m.dims.d_mlp ? `${formatCount(m.dims.d_mlp)} MLP` : null]
    .filter(Boolean)
    .join(" · ");

export function useLiveStatus() {
  return useQuery({
    queryKey: ["live-status"],
    queryFn: scopeApi.status,
    refetchInterval: (query) => (query.state.data?.state === "loading" ? 1000 : 6000),
    retry: false,
  });
}

export function useLoadModel() {
  const client = useQueryClient();
  return async (path: string) => {
    resetSession();
    selectModel(path);
    const status = await scopeApi.load(path);
    client.setQueryData<LiveStatus>(["live-status"], status);
  };
}

interface Props {
  status: LiveStatus | undefined;
  /** Called after a model is chosen, to close a popover. */
  onDone?: () => void;
  compact?: boolean;
}

/** The local model library: every checkpoint with a readable config. */
export function ModelPicker({ status, onDone, compact }: Props) {
  const models = useQuery({ queryKey: ["models"], queryFn: scopeApi.models, staleTime: 60_000 });
  const selected = useScope((s) => s.modelPath);
  const load = useLoadModel();
  const client = useQueryClient();
  const loadedPath = status?.state === "ready" || status?.state === "loading" ? status.target?.path : null;

  if (models.isLoading) return <div className="p-6 text-sm text-ink-500">Reading the model cache…</div>;
  if (models.error) return <div className="p-6 text-sm text-status-fail">{(models.error as Error).message}</div>;
  const list = models.data?.models ?? [];
  if (!list.length) {
    return (
      <div className="p-6 max-w-md text-sm text-ink-300 leading-relaxed">
        <p className="font-serif text-xl text-ink-50 mb-2">No models on this machine yet</p>
        <p>
          Xenon looks in the Hugging Face cache and in every directory listed in <span className="num">XENON_MODEL_DIRS</span>.
          Download a checkpoint, for example <span className="num">hf download openai-community/gpt2</span>, then reopen this page.
        </p>
      </div>
    );
  }
  return (
    <ul className={clsx("divide-y divide-ink-800", compact ? "max-h-[70vh] overflow-auto" : "")}>
      {list.map((m) => {
        const isLoaded = loadedPath === m.path;
        const loading = isLoaded && status?.state === "loading";
        return (
          <li
            key={m.path}
            className={clsx("group flex items-center gap-4 px-4 py-3 transition-colors", selected === m.path ? "bg-ink-850" : "hover:bg-ink-850/60")}
          >
            <button
              type="button"
              className="flex-1 min-w-0 text-left"
              onClick={() => {
                selectModel(m.path);
                onDone?.();
              }}
            >
              <div className="flex items-baseline gap-2">
                <span className="font-serif text-[1.08rem] leading-tight text-ink-50 truncate">{m.id.split("/").pop()}</span>
                <span className="text-[0.72rem] text-ink-500 truncate">{m.id.includes("/") ? m.id.split("/")[0] : ""}</span>
              </div>
              <div className="mt-0.5 text-[0.74rem] text-ink-400 num">
                {describeDims(m)}
                {m.size_bytes ? <span className="text-ink-500"> · {formatBytes(m.size_bytes)}</span> : null}
              </div>
              {!m.loadable && m.reason ? <div className="mt-0.5 text-[0.72rem] text-ink-500">{m.reason} The architecture is still viewable.</div> : null}
            </button>
            {isLoaded ? (
              <span className="flex items-center gap-1.5 text-[0.74rem] text-ink-300">
                <span className={clsx("dot", loading ? "bg-live animate-breathe" : "bg-status-ok")} />
                {loading ? "loading" : "loaded"}
              </span>
            ) : m.loadable ? (
              <button
                type="button"
                className="btn"
                disabled={status?.state === "loading"}
                onClick={() => {
                  void load(m.path).catch((error: Error) => client.setQueryData<LiveStatus>(["live-status"], (old) => (old ? { ...old, state: "error", error: error.message } : old)));
                  onDone?.();
                }}
              >
                Load
              </button>
            ) : null}
          </li>
        );
      })}
    </ul>
  );
}
