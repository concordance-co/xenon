import { memo, useMemo } from "react";
import clsx from "clsx";
import { css, palette, useTheme } from "@/lib/theme";
import { setPlayhead, toggleSelection, useScope } from "./store";
import type { TraceData } from "./types";

interface Wash {
  values: ArrayLike<number>;
  scale: number;
  label: string;
}

/** The washed value for each token, from the focused head or the focused neuron. */
function useWash(trace: TraceData): Wash | null {
  const focus = useScope((s) => s.focus);
  const series = useScope((s) => (focus ? s.series[trace.id]?.[focus] : undefined));
  const attention = useScope((s) => s.attention);
  const head = useScope((s) => s.head);
  const playhead = useScope((s) => s.playhead);
  const view = useScope((s) => s.view);
  return useMemo(() => {
    if (view === "attention" && attention && head !== null && attention.traceId === trace.id && playhead < attention.tokens) {
      const T = attention.tokens;
      const row = attention.data.subarray(head * T * T + playhead * T, head * T * T + (playhead + 1) * T);
      return { values: Array.from(row, (v) => v / 255), scale: 1, label: `attention from token ${playhead}, layer ${attention.layer} head ${head}` };
    }
    if (focus && series?.length) {
      let peak = 1e-6;
      for (const v of series) peak = Math.max(peak, Math.abs(v));
      return { values: series, scale: peak, label: `neuron ${focus}` };
    }
    return null;
  }, [view, attention, head, playhead, focus, series, trace.id]);
}

const display = (text: string) => text.replace(/\n/g, "↵\n");

/** The prompt and its continuation as reading text. Hover moves the playhead. */
export const TokenText = memo(function TokenText({ trace, muted = false }: { trace: TraceData; muted?: boolean }) {
  const theme = useTheme();
  const playhead = useScope((s) => s.playhead);
  const selection = useScope((s) => s.selection);
  const interactive = !muted;
  const wash = useWash(trace);
  const p = useMemo(() => palette("ink-950"), [theme]);

  return (
    <div
      className={clsx(
        "font-serif whitespace-pre-wrap break-words leading-[1.72]",
        muted ? "text-[0.98rem] text-ink-400" : "text-[1.14rem]",
      )}
      onMouseLeave={undefined}
    >
      {trace.tokens.map((token, index) => {
        const generated = index >= trace.nPrompt;
        const value = interactive && wash && index < wash.values.length ? wash.values[index] : 0;
        const amount = wash ? Math.min(1, Math.abs(value) / wash.scale) : 0;
        const washed = interactive && wash !== null && amount > 0.04;
        // A linear wash at partial strength keeps the text itself readable.
        const tone = value >= 0 ? p.pos : p.neg;
        const strength = value < 0 && p.theme === "paper" ? 0.42 : 0.62;   // indigo on paper stays light enough to read through
        const style = washed ? { backgroundColor: css(tone, 0.06 + strength * amount) } : undefined;
        return (
          <span
            key={index}
            data-token={index}
            style={style}
            onMouseEnter={interactive && !trace.streaming ? () => setPlayhead(index) : undefined}
            onClick={interactive ? (event) => toggleSelection(index, event.shiftKey || event.metaKey) : undefined}
            className={clsx(
              "py-[0.14em] transition-[background-color] duration-150",
              interactive && "cursor-default",
              token.special && "font-mono text-[0.72em] text-ink-500",
              !muted && (generated ? "text-ink-50" : "text-ink-300"),
              interactive && index === playhead && "outline outline-1 outline-ink-50 outline-offset-0",
              interactive && selection.includes(index) && "underline decoration-live decoration-2 underline-offset-[5px]",
              trace.streaming && index === trace.tokens.length - 1 && "animate-rise",
            )}
          >
            {display(token.text)}
          </span>
        );
      })}
      {trace.streaming ? <span className="inline-block w-[0.5em] h-[1em] translate-y-[0.15em] ml-px bg-live animate-breathe rounded-[1px]" /> : null}
    </div>
  );
});
