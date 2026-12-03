import { useEffect, useMemo, useRef, useState } from "react";
import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { formatCount, formatInt, formatValue } from "@/lib/format";
import { palette, useTheme } from "@/lib/theme";
import { scopeApi } from "./api";
import { discover, pin, setScope, useScope } from "./store";
import { visible } from "./tower/scene";
import type { Component, LiveModelInfo, ModelDescription, TopResult, WeightPreview } from "./types";
import { neuronKey, parseKey } from "./types";

function Section({ title, aside, children }: { title: string; aside?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section className="px-5 py-4 border-b border-ink-800">
      <header className="flex items-baseline justify-between gap-3 mb-2.5">
        <h2 className="label">{title}</h2>
        {aside}
      </header>
      {children}
    </section>
  );
}

// ----- model ------------------------------------------------------------------

const GROUPS: Array<{ key: keyof ModelDescription["params"]; label: string; shade: string }> = [
  { key: "mlp", label: "MLP", shade: "bg-ink-50" },
  { key: "attention", label: "attention", shade: "bg-ink-300" },
  { key: "embedding", label: "embedding", shade: "bg-ink-500" },
  { key: "head", label: "unembedding", shade: "bg-ink-600" },
  { key: "router", label: "router", shade: "bg-ink-600" },
  { key: "other", label: "other", shade: "bg-ink-700" },
  { key: "norm", label: "norms", shade: "bg-ink-700" },
];

function ModelPanel({ description }: { description: ModelDescription }) {
  const d = description.dims;
  const total = description.params.total;
  const groups = GROUPS.filter((g) => description.params[g.key] > 0);
  const facts: Array<[string, string]> = [
    ["layers", String(d.n_layers)],
    ["residual width", formatInt(d.d_model)],
    ["heads", d.n_heads ? `${d.n_heads}${d.n_kv_heads && d.n_kv_heads !== d.n_heads ? ` (${d.n_kv_heads} key/value)` : ""}` : "—"],
    [d.experts ? "experts" : "MLP width", d.experts ? `${d.experts} × ${formatInt(d.d_expert ?? 0)}, ${d.experts_per_token} per token` : d.d_mlp ? formatInt(d.d_mlp) : "—"],
    ["vocabulary", d.vocab ? formatInt(d.vocab) : "—"],
    ["context", d.context ? formatInt(d.context) : "—"],
    ["activation", d.activation ?? "—"],
    ["positions", d.positions ?? "—"],
  ];
  return (
    <Section title="Model" aside={<span className="num text-[0.72rem] text-ink-500">{description.model_type}</span>}>
      <div className="flex items-baseline gap-2">
        <span className="font-serif text-[2rem] leading-none text-ink-50 tracking-[-0.01em]">{total ? formatCount(total) : "—"}</span>
        <span className="text-[0.78rem] text-ink-400">parameters</span>
      </div>
      {total ? (
        <>
          <div className="mt-3 flex h-2 w-full overflow-hidden rounded-[1px]">
            {groups.map((g) => (
              <div key={g.key} className={clsx(g.shade, "h-full border-r border-ink-950 last:border-r-0")} style={{ width: `${(description.params[g.key] / total) * 100}%` }} title={`${g.label} ${formatCount(description.params[g.key])}`} />
            ))}
          </div>
          <dl className="mt-2 grid grid-cols-2 gap-x-4 gap-y-0.5 text-[0.74rem]">
            {groups.map((g) => (
              <div key={g.key} className="flex items-center gap-1.5">
                <span className={clsx("w-2 h-2 rounded-[1px]", g.shade)} />
                <dt className="text-ink-400">{g.label}</dt>
                <dd className="ml-auto num text-ink-200">{((description.params[g.key] / total) * 100).toFixed(description.params[g.key] / total < 0.01 ? 2 : 1)}%</dd>
              </div>
            ))}
          </dl>
        </>
      ) : null}
      <dl className="mt-4 text-[0.78rem]">
        {facts.map(([k, v]) => (
          <div key={k} className="flex justify-between gap-3 py-[3px] border-t border-ink-800 first:border-t-0">
            <dt className="text-ink-400">{k}</dt>
            <dd className="num text-ink-100 text-right">{v}</dd>
          </div>
        ))}
      </dl>
      {description.source === "config" ? (
        <p className="mt-3 text-[0.74rem] leading-relaxed text-ink-500">Weights are not on disk. Shapes come from the config.</p>
      ) : null}
      {description.aux.length ? (
        <p className="mt-3 text-[0.74rem] leading-relaxed text-ink-500">
          Also holds {description.aux.map((a) => `${a.prefix} (${a.count} blocks, ${formatCount(a.params)})`).join(", ")}. The view shows the language stack.
        </p>
      ) : null}
    </Section>
  );
}

// ----- layer ------------------------------------------------------------------

function WeightCanvas({ preview }: { preview: WeightPreview }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    const [rows, cols] = preview.grid_shape;
    canvas.width = cols;
    canvas.height = rows;
    const context = canvas.getContext("2d")!;
    const image = context.createImageData(cols, rows);
    const p = palette("ink-900");
    let peak = 1e-12;
    for (const row of preview.grid) for (const v of row) peak = Math.max(peak, v);
    for (let r = 0; r < rows; r++) {
      for (let c = 0; c < cols; c++) {
        const t = Math.sqrt(preview.grid[r][c] / peak);
        const k = (r * cols + c) * 4;
        for (let ch = 0; ch < 3; ch++) image.data[k + ch] = (p.raised[ch] + (p.strong[ch] - p.raised[ch]) * t) * 255;
        image.data[k + 3] = 255;
      }
    }
    context.putImageData(image, 0, 0);
  }, [preview, theme]);
  return <canvas ref={ref} className="w-full border border-ink-800 rounded-[2px]" style={{ imageRendering: "pixelated", aspectRatio: `${preview.grid_shape[1]} / ${preview.grid_shape[0]}`, maxHeight: 220 }} />;
}

function WeightView({ path, tensor }: { path: string; tensor: string }) {
  const query = useQuery({ queryKey: ["weight", path, tensor], queryFn: () => scopeApi.weight(path, tensor, 128), staleTime: Infinity, retry: false });
  if (query.isLoading) return <div className="py-3 text-[0.74rem] text-ink-500">Reading the tensor from disk…</div>;
  if (query.error || !query.data) return <div className="py-3 text-[0.74rem] text-status-fail">{(query.error as Error)?.message ?? "Unavailable"}</div>;
  const s = query.data.stats;
  return (
    <div className="pt-2 pb-3 animate-rise">
      <WeightCanvas preview={query.data} />
      <p className="mt-1.5 text-[0.7rem] leading-relaxed text-ink-500">
        Each cell is the root mean square of a block of weights. Darker is larger.
      </p>
      <dl className="mt-1.5 grid grid-cols-2 gap-x-4 text-[0.72rem] num">
        <div className="flex justify-between"><dt className="text-ink-500 font-sans">std</dt><dd>{s.std.toPrecision(3)}</dd></div>
        <div className="flex justify-between"><dt className="text-ink-500 font-sans">norm</dt><dd>{formatValue(s.frobenius)}</dd></div>
        <div className="flex justify-between"><dt className="text-ink-500 font-sans">min</dt><dd>{formatValue(s.min)}</dd></div>
        <div className="flex justify-between"><dt className="text-ink-500 font-sans">max</dt><dd>{formatValue(s.max)}</dd></div>
      </dl>
    </div>
  );
}

const GROUP_LABEL: Record<Component["group"], string> = { attention: "Attention", mlp: "MLP", router: "Router", norm: "Norms", other: "Other" };

function LayerPanel({ description, layer }: { description: ModelDescription; layer: number }) {
  const [open, setOpen] = useState<string | null>(null);
  const stack = description.stack;
  useEffect(() => setOpen(null), [layer, description.path]);
  if (!stack) return null;
  const components = stack.signatures[stack.layers[layer]] ?? [];
  const kind = description.dims.layer_types?.[layer];
  const grouped = (["attention", "mlp", "router", "norm", "other"] as const)
    .map((group) => ({ group, items: components.filter((c) => c.group === group) }))
    .filter((g) => g.items.length);
  const canPreview = description.source === "safetensors";
  return (
    <Section
      title={`Layer ${layer}`}
      aside={
        <span className="flex items-center gap-2">
          <button type="button" className="text-ink-500 hover:text-ink-50 num text-[0.8rem] disabled:opacity-30" disabled={layer === 0} onClick={() => setScope({ layer: layer - 1 })} aria-label="Previous layer">←</button>
          <button type="button" className="text-ink-500 hover:text-ink-50 num text-[0.8rem] disabled:opacity-30" disabled={layer >= stack.count - 1} onClick={() => setScope({ layer: layer + 1 })} aria-label="Next layer">→</button>
        </span>
      }
    >
      <div className="text-[0.76rem] text-ink-400 mb-2">
        <span className="num text-ink-100">{formatCount(stack.layer_params[layer])}</span> parameters{kind ? <span> · {kind.replace(/_/g, " ")}</span> : null}
      </div>
      {grouped.map(({ group, items }) => (
        <div key={group} className="mt-2.5">
          <div className="text-[0.7rem] text-ink-500 mb-0.5">{GROUP_LABEL[group]}</div>
          {items.map((c) => {
            const tensor = `${stack.prefix}.${layer}.${c.name}`;
            const previewable = canPreview && c.count === 1 && c.shape.length >= 2;
            return (
              <div key={c.name} className="border-t border-ink-800">
                <button
                  type="button"
                  disabled={!previewable}
                  onClick={() => setOpen(open === tensor ? null : tensor)}
                  className={clsx("w-full flex items-baseline gap-2 py-[5px] text-left text-[0.76rem]", previewable && "hover:text-ink-50")}
                  title={previewable ? "Show the weights" : undefined}
                >
                  <span className="num text-ink-200 truncate">{c.name.replace(/\.weight$/, "")}</span>
                  <span className="ml-auto num text-ink-400 whitespace-nowrap">
                    {c.count > 1 ? `${c.count} × ` : ""}
                    {c.shape.map(formatInt).join(" × ")}
                  </span>
                </button>
                {open === tensor ? <WeightView path={description.path} tensor={tensor} /> : null}
              </div>
            );
          })}
        </div>
      ))}
    </Section>
  );
}

// ----- neuron -----------------------------------------------------------------

function NeuronPanel({ neuron, model }: { neuron: string; model: LiveModelInfo }) {
  const { layer, unit } = parseKey(neuron);
  const profile = useQuery({ queryKey: ["profile", model.model_id, layer, unit], queryFn: () => scopeApi.profile(layer, unit), staleTime: Infinity, retry: false });
  const series = useScope((s) => (s.trace ? s.series[s.trace.id]?.[neuron] : undefined));
  const range = useMemo(() => {
    if (!series?.length) return null;
    let lo = Infinity, hi = -Infinity, at = 0;
    series.forEach((v, i) => {
      if (v < lo) lo = v;
      if (v > hi) { hi = v; at = i; }
    });
    return { lo, hi, at };
  }, [series]);
  const peakToken = useScope((s) => (range ? s.trace?.tokens[range.at]?.text : undefined));
  const column = (title: string, rows: Array<{ id: number; text: string; effect: number }>, tone: string) => (
    <div className="min-w-0">
      <div className="text-[0.7rem] text-ink-500 mb-1">{title}</div>
      <ul className="space-y-[1px]">
        {rows.map((row) => (
          <li key={row.id} className="flex items-baseline gap-2 text-[0.8rem]">
            <span className="font-serif text-ink-100 truncate">{visible(row.text) || "∅"}</span>
            <span className={clsx("ml-auto num text-[0.68rem]", tone)}>{row.effect > 0 ? "+" : ""}{row.effect.toFixed(2)}</span>
          </li>
        ))}
      </ul>
    </div>
  );
  return (
    <Section title="Neuron" aside={<span className="num text-[0.8rem] text-ink-50">{layer}·{unit}</span>}>
      {range ? (
        <p className="text-[0.78rem] leading-relaxed text-ink-300">
          In this text it ranges from <span className="num text-ink-50">{formatValue(range.lo)}</span> to{" "}
          <span className="num text-ink-50">{formatValue(range.hi)}</span>, peaking on{" "}
          <button type="button" className="font-serif text-ink-50 link" onClick={() => setScope({ playhead: range.at })}>{visible(peakToken ?? "")}</button>.
        </p>
      ) : (
        <p className="text-[0.78rem] text-ink-500">Trace a prompt to see when it fires.</p>
      )}
      {profile.data ? (
        <>
          <div className="mt-3 grid grid-cols-2 gap-4">
            {column("raises", profile.data.promotes.slice(0, 10), "text-pos")}
            {column("lowers", profile.data.suppresses.slice(0, 10), "text-neg")}
          </div>
          <p className="mt-2.5 text-[0.7rem] leading-relaxed text-ink-500">
            Direct effect of the output weights on token logits. Paths through later layers are not included. Values are the {model.neuron_quantity}.
          </p>
        </>
      ) : profile.isLoading ? (
        <div className="mt-3 text-[0.74rem] text-ink-500">Reading output weights…</div>
      ) : null}
    </Section>
  );
}

// ----- discovery --------------------------------------------------------------

const MODE_COPY: Record<TopResult["mode"], { label: string; help: string }> = {
  active: { label: "Active", help: "Largest activations at the selected tokens." },
  selective: { label: "Selective", help: "Fires here far more than on the other tokens of this text." },
  attribution: { label: "Writes", help: "Largest direct contribution to the predicted token's logit." },
};

function Discovery() {
  const trace = useScope((s) => s.trace);
  const discovery = useScope((s) => s.discovery);
  // Select stable references; a selector must not build a new array on each call.
  const selection = useScope((s) => s.selection);
  const playhead = useScope((s) => s.playhead);
  const positions = useMemo(() => (selection.length ? selection : [playhead]), [selection, playhead]);
  const layer = useScope((s) => s.layer);
  const pinned = useScope((s) => s.pinned);
  const traceId = trace?.id;
  const streaming = trace?.streaming ?? false;
  const key = positions.join(",");
  useEffect(() => {
    if (!traceId || streaming) return;
    const timer = window.setTimeout(() => void discover(), 160);
    return () => window.clearTimeout(timer);
  }, [traceId, streaming, key, discovery.mode, layer]);

  if (!trace) return null;
  const rows = discovery.result?.neurons ?? [];
  const peak = rows.reduce((m, r) => Math.max(m, Math.abs(r.score)), 1e-9);
  const where = positions.length === 1 ? visible(trace.tokens[positions[0]]?.text ?? "") : `${positions.length} tokens`;
  return (
    <Section
      title="Find neurons"
      aside={
        <div className="seg">
          {(Object.keys(MODE_COPY) as TopResult["mode"][]).map((mode) => (
            <button key={mode} type="button" aria-pressed={discovery.mode === mode} onClick={() => void discover(mode)}>
              {MODE_COPY[mode].label}
            </button>
          ))}
        </div>
      }
    >
      <p className="text-[0.76rem] leading-relaxed text-ink-400">
        {MODE_COPY[discovery.mode].help} At <span className="font-serif text-ink-50">{where}</span>
        {layer !== null ? <> in layer <span className="num text-ink-50">{layer}</span></> : null}
        {discovery.mode === "attribution" && discovery.result?.target ? <>, toward <span className="font-serif text-ink-50">{visible(discovery.result.target.text)}</span></> : null}.
      </p>
      {discovery.error ? <p className="mt-2 text-[0.76rem] text-status-fail">{discovery.error}</p> : null}
      {streaming ? <p className="mt-2 text-[0.76rem] text-ink-500">Available when generation finishes.</p> : null}
      <ul className={clsx("mt-2 transition-opacity", discovery.loading && "opacity-50")}>
        {rows.map((row) => {
          const id = neuronKey(row.layer, row.unit);
          const isPinned = pinned.includes(id);
          const width = `${(Math.abs(row.score) / peak) * 100}%`;
          return (
            <li key={id}>
              <button
                type="button"
                onClick={() => pin(row.layer, row.unit)}
                className="group w-full grid grid-cols-[5.5rem_minmax(0,1fr)_3.4rem] items-center gap-2 py-[3px] text-left hover:bg-ink-850 rounded-[2px] -mx-1 px-1"
                title="Pin this neuron"
              >
                <span className={clsx("num text-[0.76rem]", isPinned ? "text-ink-50" : "text-ink-200")}>
                  {isPinned ? "● " : ""}{row.layer}<span className="text-ink-500">·</span>{row.unit}
                </span>
                <span className="relative h-[5px]">
                  <span className={clsx("absolute inset-y-0 left-0 rounded-[1px]", row.score >= 0 ? "bg-pos" : "bg-neg")} style={{ width }} />
                </span>
                <span className="num text-[0.7rem] text-ink-400 text-right">{formatValue(row.score)}</span>
              </button>
            </li>
          );
        })}
      </ul>
    </Section>
  );
}

// ----- inspector --------------------------------------------------------------

interface Props {
  description: ModelDescription;
  model: LiveModelInfo | null;
}

export function Inspector({ description, model }: Props) {
  const layer = useScope((s) => s.layer);
  const focus = useScope((s) => s.focus);
  return (
    <aside className="h-full overflow-y-auto border-l border-ink-800 bg-ink-950">
      {model && focus ? <NeuronPanel neuron={focus} model={model} /> : null}
      {model ? <Discovery /> : null}
      {layer !== null && layer < (description.stack?.count ?? 0) ? <LayerPanel description={description} layer={layer} /> : null}
      <ModelPanel description={description} />
    </aside>
  );
}
