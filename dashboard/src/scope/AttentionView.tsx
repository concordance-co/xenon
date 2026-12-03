import { useEffect, useRef } from "react";
import clsx from "clsx";
import { palette, useTheme } from "@/lib/theme";
import { loadAttention, setScope, useScope } from "./store";

function Head({ index, tokens, data, playhead, selected }: { index: number; tokens: number; data: Uint8Array; playhead: number; selected: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const theme = useTheme();
  useEffect(() => {
    const canvas = ref.current;
    if (!canvas) return;
    canvas.width = tokens;
    canvas.height = tokens;
    const g = canvas.getContext("2d")!;
    const image = g.createImageData(tokens, tokens);
    const p = palette("ink-900");
    const offset = index * tokens * tokens;
    for (let k = 0; k < tokens * tokens; k++) {
      const t = Math.sqrt(data[offset + k] / 255);
      for (let ch = 0; ch < 3; ch++) image.data[k * 4 + ch] = (p.raised[ch] + (p.strong[ch] - p.raised[ch]) * t) * 255;
      image.data[k * 4 + 3] = 255;
    }
    g.putImageData(image, 0, 0);
  }, [index, tokens, data, theme]);
  return (
    <button
      type="button"
      onClick={() => setScope({ head: selected ? null : index })}
      aria-pressed={selected}
      title={`Head ${index}. Rows read from the query token, columns from the token attended to.`}
      className={clsx("group relative block text-left transition-opacity", selected ? "" : "hover:opacity-100")}
    >
      <div className={clsx("relative border rounded-[2px] overflow-hidden", selected ? "border-ink-50" : "border-ink-800 group-hover:border-ink-500")}>
        <canvas ref={ref} className="block w-full aspect-square" style={{ imageRendering: "pixelated" }} />
        {playhead < tokens ? (
          <span className="absolute left-0 right-0 border-t border-live pointer-events-none" style={{ top: `${((playhead + 0.5) / tokens) * 100}%` }} />
        ) : null}
      </div>
      <div className={clsx("mt-0.5 num text-[0.66rem]", selected ? "text-ink-50" : "text-ink-500")}>{index}</div>
    </button>
  );
}

/** Attention patterns of one layer, one small square per head. */
export function AttentionView({ layers }: { layers: number }) {
  const trace = useScope((s) => s.trace);
  const layer = useScope((s) => s.layer);
  const attention = useScope((s) => s.attention);
  const head = useScope((s) => s.head);
  const playhead = useScope((s) => s.playhead);
  const shown = layer ?? Math.floor(layers / 2);
  const traceId = trace?.id;
  const streaming = trace?.streaming ?? false;

  useEffect(() => {
    if (traceId && !streaming) void loadAttention(shown);
  }, [traceId, streaming, shown]);

  if (!trace) return <div className="absolute inset-0 grid place-items-center text-sm text-ink-500">Trace a prompt to see attention.</div>;
  const ready = attention && attention.traceId === trace.id && attention.layer === shown ? attention : null;
  return (
    <div className="absolute inset-0 px-5 pt-4 pb-3 flex flex-col">
      <div className="flex items-center gap-3 mb-3 text-[0.76rem] text-ink-400">
        <span className="label">Attention</span>
        <span className="flex items-center gap-1.5">
          layer
          <button type="button" className="text-ink-500 hover:text-ink-50 disabled:opacity-30" disabled={shown === 0} onClick={() => setScope({ layer: shown - 1, head: null })} aria-label="Previous layer">←</button>
          <span className="num text-ink-50 w-5 text-center">{shown}</span>
          <button type="button" className="text-ink-500 hover:text-ink-50 disabled:opacity-30" disabled={shown >= layers - 1} onClick={() => setScope({ layer: shown + 1, head: null })} aria-label="Next layer">→</button>
        </span>
        <span>{head === null ? "Pick a head to wash the text with where the current token looks." : `Head ${head} colors the text below.`}</span>
      </div>
      {ready ? (
        <div className="flex-1 min-h-0 overflow-auto">
          <div className="grid gap-x-3 gap-y-2" style={{ gridTemplateColumns: `repeat(auto-fill, minmax(${ready.heads > 16 ? 84 : 112}px, 1fr))` }}>
            {Array.from({ length: ready.heads }, (_, i) => (
              <Head key={i} index={i} tokens={ready.tokens} data={ready.data} playhead={playhead} selected={head === i} />
            ))}
          </div>
        </div>
      ) : (
        <div className="flex-1 grid place-items-center text-sm text-ink-500">{streaming ? "Available when generation finishes." : "Reading attention…"}</div>
      )}
    </div>
  );
}
