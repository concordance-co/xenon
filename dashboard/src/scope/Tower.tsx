import { useEffect, useRef, useState } from "react";
import { useTheme } from "@/lib/theme";
import { formatValue } from "@/lib/format";
import { TowerScene, type Hover, visible } from "./tower/scene";
import { cachedFrame, getFrame, getScope, pin, setScope, useScope } from "./store";
import { parseKey, type ModelDescription } from "./types";

interface Props {
  description: ModelDescription;
  /** True when the model on screen is the one loaded in the live session. */
  live: boolean;
}

/** The model as a row of sheets, lit by the trace at the playhead. */
export function Tower({ description, live }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const scene = useRef<TowerScene | null>(null);
  const [hover, setHover] = useState<Hover | null>(null);
  const theme = useTheme();
  const trace = useScope((s) => s.trace);
  const playhead = useScope((s) => s.playhead);
  const layer = useScope((s) => s.layer);
  const pinned = useScope((s) => s.pinned);
  const playing = useScope((s) => s.playing);
  const shownTrace = live ? trace : null;

  useEffect(() => {
    if (!host.current) return;
    const instance = new TowerScene(host.current, description, {
      onHover: setHover,
      onPickLayer: (index) => setScope({ layer: index }),
      onPickNeuron: (index, unit) => pin(index, unit),
    });
    scene.current = instance;
    instance.setFocus(getScope().layer, false);
    return () => {
      instance.dispose();
      scene.current = null;
    };
  }, [description]);

  useEffect(() => scene.current?.applyTheme(), [theme]);
  useEffect(() => scene.current?.setFocus(layer), [layer, description]);
  useEffect(() => scene.current?.setPinned(live ? pinned.map(parseKey) : []), [pinned, live, description]);

  const traceId = shownTrace?.id ?? null;
  const length = shownTrace?.tokens.length ?? 0;
  const streaming = shownTrace?.streaming ?? false;
  useEffect(() => {
    const instance = scene.current;
    if (!instance) return;
    if (!shownTrace || !traceId || playhead >= length) {
      instance.setFrame(null, null, 0);
      instance.setLayerLabels(null);
      instance.setAttentionStrength(null);
      return;
    }
    const layers = instance.layout.layers;
    instance.setLayerLabels(
      Array.from({ length: layers }, (_, i) => {
        const id = shownTrace.lensIds[i + 1]?.[playhead]?.[0];
        return { top: id === undefined ? null : shownTrace.vocabulary[id] ?? null, strength: shownTrace.lensProbs[i + 1]?.[playhead]?.[0] ?? 0 };
      }),
    );
    instance.setAttentionStrength(
      shownTrace.attnNorm.map((row) => {
        // Position 0 often dominates the norm; scale by the largest later position.
        const peak = row.reduce((m, v, i) => (i > 0 || row.length === 1 ? Math.max(m, v) : m), 1e-9);
        return row[playhead] / peak;
      }),
    );
    if (!instance.layout.hasNeurons) return;
    let cancelled = false;
    const sweep = streaming ? 260 : playing ? 300 : cachedFrame(traceId, playhead) ? 110 : 200;
    getFrame(traceId, playhead)
      .then((frame) => {
        if (!cancelled && scene.current === instance) instance.setFrame(frame, getScope().trace?.scales ?? null, sweep);
      })
      .catch(() => undefined);
    return () => {
      cancelled = true;
    };
    // The trace object changes identity on every streamed token; depend on what the frame needs.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [traceId, playhead, length > playhead, description, shownTrace?.scales]);

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape" && getScope().layer !== null) setScope({ layer: null });
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const token = shownTrace?.tokens[playhead];
  return (
    <div className="absolute inset-0">
      <div ref={host} className="absolute inset-0 cursor-grab active:cursor-grabbing" />
      {hover ? (
        <div
          className="absolute pointer-events-none z-10 px-2 py-1 rounded-[3px] bg-ink-50 text-ink-950 text-[0.72rem] num shadow-lift"
          style={{ left: Math.min(hover.x + 14, (host.current?.clientWidth ?? 0) - 170), top: hover.y + 14 }}
        >
          <span>layer {hover.layer}</span>
          {hover.unit !== null ? <span> · neuron {hover.unit}</span> : null}
          {hover.value !== null ? <span className="ml-2 opacity-80">{formatValue(hover.value)}</span> : null}
          <span className="ml-2 opacity-60 font-sans">
            {layer === hover.layer && hover.unit !== null ? "click to pin" : "click to open"}
          </span>
        </div>
      ) : null}
      <div className="absolute left-5 bottom-4 flex items-center gap-3 text-[0.72rem] text-ink-500 pointer-events-none">
        {layer !== null ? (
          <button type="button" className="btn pointer-events-auto" onClick={() => setScope({ layer: null })}>
            ← Whole model <span className="text-ink-500 num">esc</span>
          </button>
        ) : (
          <span>Drag to turn · scroll to zoom · click a sheet to open it</span>
        )}
      </div>
      {token && layer === null ? (
        <div className="absolute right-5 bottom-4 text-right pointer-events-none">
          <div className="label">at token {playhead}</div>
          <div className="font-serif text-[1.35rem] leading-tight text-ink-50">{visible(token.text)}</div>
        </div>
      ) : null}
    </div>
  );
}
