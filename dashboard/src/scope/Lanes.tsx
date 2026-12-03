import { useMemo } from "react";
import clsx from "clsx";
import { formatValue } from "@/lib/format";
import { setEdit, setPlayhead, setScope, unpin, useScope, type NeuronEditState } from "./store";
import { parseKey } from "./types";

const W = 1000;
const H = 44;

function paths(series: number[], length: number, peak: number) {
  const x = (i: number) => ((i + 0.5) / length) * W;
  const y = (v: number) => H / 2 - (v / peak) * (H / 2 - 3);
  let line = "";
  let pos = `M${x(0)},${H / 2}`;
  let neg = `M${x(0)},${H / 2}`;
  series.forEach((v, i) => {
    line += `${i ? "L" : "M"}${x(i).toFixed(1)},${y(v).toFixed(1)}`;
    pos += `L${x(i).toFixed(1)},${y(Math.max(v, 0)).toFixed(1)}`;
    neg += `L${x(i).toFixed(1)},${y(Math.min(v, 0)).toFixed(1)}`;
  });
  const end = `L${x(series.length - 1).toFixed(1)},${H / 2}Z`;
  return { line, pos: pos + end, neg: neg + end };
}

const MODES: Array<{ mode: NeuronEditState["mode"]; glyph: string; title: string }> = [
  { mode: "scale", glyph: "×", title: "Multiply the activation" },
  { mode: "add", glyph: "+", title: "Add to the activation" },
  { mode: "replace", glyph: "=", title: "Set the activation" },
];

function Lane({ neuron, length, playhead }: { neuron: string; length: number; playhead: number }) {
  const traceId = useScope((s) => s.trace?.id);
  const baselineId = useScope((s) => s.baseline?.id);
  const series = useScope((s) => (traceId ? s.series[traceId]?.[neuron] : undefined));
  const baseline = useScope((s) => (baselineId ? s.series[baselineId]?.[neuron] : undefined));
  const focused = useScope((s) => s.focus === neuron);
  const edit = useScope((s) => s.edits[neuron]);
  const { layer, unit } = parseKey(neuron);

  const drawn = useMemo(() => {
    if (!series?.length) return null;
    let peak = 1e-6;
    for (const v of series) peak = Math.max(peak, Math.abs(v));
    if (baseline) for (const v of baseline) peak = Math.max(peak, Math.abs(v));
    return { peak, main: paths(series, length, peak), ghost: baseline?.length ? paths(baseline, length, peak) : null };
  }, [series, baseline, length]);

  const value = series && playhead < series.length ? series[playhead] : null;
  const current: NeuronEditState = edit ?? { mode: "scale", value: 0, on: false };

  return (
    <div
      className={clsx(
        "group grid grid-cols-[7.5rem_minmax(0,1fr)_auto] items-center gap-3 pl-5 pr-4 h-[52px] border-t border-ink-800 transition-colors",
        focused ? "bg-ink-900" : "hover:bg-ink-900/60",
      )}
      onClick={() => setScope({ focus: neuron })}
    >
      <div className="min-w-0">
        <div className="flex items-baseline gap-1.5">
          <span className={clsx("w-1.5 h-1.5 rounded-full shrink-0 translate-y-[-1px]", focused ? "bg-ink-50" : "bg-ink-600")} />
          <span className="num text-[0.8rem] text-ink-50">
            {layer}<span className="text-ink-500">·</span>{unit}
          </span>
        </div>
        <div className="num text-[0.7rem] text-ink-400 pl-3">{value === null ? "—" : formatValue(value)}</div>
      </div>
      <svg
        viewBox={`0 0 ${W} ${H}`}
        preserveAspectRatio="none"
        className="w-full h-[44px] overflow-visible cursor-crosshair"
        onMouseMove={(event) => {
          const box = event.currentTarget.getBoundingClientRect();
          setPlayhead(Math.floor(((event.clientX - box.left) / box.width) * length));
        }}
      >
        <line x1={0} x2={W} y1={H / 2} y2={H / 2} className="stroke-ink-700" strokeWidth={1} vectorEffect="non-scaling-stroke" />
        {drawn?.ghost ? <path d={drawn.ghost.line} fill="none" className="stroke-ink-500" strokeWidth={1} strokeDasharray="3 3" vectorEffect="non-scaling-stroke" /> : null}
        {drawn ? (
          <>
            <path d={drawn.main.pos} className="fill-pos/30" />
            <path d={drawn.main.neg} className="fill-neg/30" />
            <path d={drawn.main.line} fill="none" className="stroke-ink-50" strokeWidth={1.15} vectorEffect="non-scaling-stroke" strokeLinejoin="round" />
          </>
        ) : null}
        {length > 0 ? (
          <line
            x1={((playhead + 0.5) / length) * W}
            x2={((playhead + 0.5) / length) * W}
            y1={0}
            y2={H}
            className="stroke-ink-50"
            strokeWidth={1}
            vectorEffect="non-scaling-stroke"
            opacity={0.55}
          />
        ) : null}
      </svg>
      <div className="flex items-center gap-1.5" onClick={(event) => event.stopPropagation()}>
        <div className={clsx("flex items-center rounded-[3px] border transition-colors", current.on ? "border-ink-50" : "border-ink-700")}>
          {MODES.map((m) => (
            <button
              key={m.mode}
              type="button"
              title={m.title}
              onClick={() => setEdit(neuron, { ...current, mode: m.mode })}
              className={clsx("w-5 h-6 text-[0.8rem] num transition-colors", current.mode === m.mode ? "text-ink-50" : "text-ink-500 hover:text-ink-200")}
            >
              {m.glyph}
            </button>
          ))}
          <input
            type="number"
            step="any"
            value={Number.isFinite(current.value) ? current.value : ""}
            onChange={(event) => setEdit(neuron, { ...current, value: event.target.value === "" ? NaN : Number(event.target.value) })}
            className="w-14 h-6 px-1 bg-transparent num text-[0.76rem] text-ink-50 border-l border-ink-700 focus:outline-none"
            aria-label={`Edit value for neuron ${neuron}`}
          />
        </div>
        <button
          type="button"
          onClick={() => setEdit(neuron, { ...current, on: !current.on })}
          aria-pressed={current.on}
          title={current.on ? "This edit applies to the next run" : "Apply this edit to the next run"}
          className={clsx(
            "h-6 px-2 rounded-[3px] text-[0.7rem] font-medium uppercase tracking-wider border transition-colors",
            current.on ? "bg-ink-50 text-ink-950 border-ink-50" : "border-ink-700 text-ink-400 hover:text-ink-50 hover:border-ink-500",
          )}
        >
          steer
        </button>
        <button
          type="button"
          onClick={() => unpin(neuron)}
          title="Remove"
          aria-label={`Remove neuron ${neuron}`}
          className="w-5 h-6 text-ink-500 hover:text-ink-50 opacity-0 group-hover:opacity-100 focus-visible:opacity-100 transition-opacity"
        >
          ×
        </button>
      </div>
    </div>
  );
}

/** One row per pinned neuron: its activation across the tokens of the trace. */
export function Lanes() {
  const pinned = useScope((s) => s.pinned);
  const length = useScope((s) => s.trace?.tokens.length ?? 0);
  const playhead = useScope((s) => s.playhead);
  if (!pinned.length) return null;
  return (
    <div>
      {pinned.map((neuron) => (
        <Lane key={neuron} neuron={neuron} length={length} playhead={playhead} />
      ))}
    </div>
  );
}
