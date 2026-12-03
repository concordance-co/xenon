import { useEffect, useRef, useState } from "react";
import { css, palette, useTheme } from "@/lib/theme";
import { setPlayhead, setScope, useScope } from "./store";
import { visible } from "./tower/scene";

const CELL_W = 58;
const HEAD_H = 26;
const GUTTER = 34;

interface Tip {
  x: number;
  y: number;
  layer: number;
  token: number;
}

/**
 * Logit lens: the model's top prediction read from the residual stream at each
 * depth and token. Vermilion marks cells that already agree with the final layer.
 */
export function LensGrid() {
  const trace = useScope((s) => s.trace);
  const playhead = useScope((s) => s.playhead);
  const focusLayer = useScope((s) => s.layer);
  const theme = useTheme();
  const scroller = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ width: 0, height: 0 });
  const [scroll, setScroll] = useState(0);
  const [tip, setTip] = useState<Tip | null>(null);

  useEffect(() => {
    const el = scroller.current;
    if (!el) return;
    const observer = new ResizeObserver(() => setSize({ width: el.clientWidth, height: el.clientHeight }));
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const tokens = trace?.tokens.length ?? 0;
  const rows = trace?.lensIds.length ?? 0;
  const cellH = rows ? Math.max(13, Math.min(26, (size.height - HEAD_H - 12) / rows)) : 18;

  // Keep the playhead column in view while tokens stream in.
  useEffect(() => {
    const el = scroller.current;
    if (!el || !trace?.streaming) return;
    el.scrollLeft = Math.max(0, (playhead + 2) * CELL_W + GUTTER - el.clientWidth);
  }, [playhead, trace?.streaming]);

  useEffect(() => {
    const node = canvas.current;
    if (!node || !trace || !size.width) return;
    const ratio = Math.min(window.devicePixelRatio, 2);
    node.width = size.width * ratio;
    node.height = size.height * ratio;
    const g = node.getContext("2d")!;
    g.setTransform(ratio, 0, 0, ratio, 0, 0);
    g.clearRect(0, 0, size.width, size.height);
    const p = palette("ink-950");
    const first = Math.max(0, Math.floor(scroll / CELL_W));
    const last = Math.min(tokens, first + Math.ceil((size.width - GUTTER) / CELL_W) + 1);
    const top = rows - 1;
    g.textBaseline = "middle";
    for (let t = first; t < last; t++) {
      const x = GUTTER + t * CELL_W - scroll;
      const finalId = trace.lensIds[top][t][0];
      for (let r = 0; r < rows; r++) {
        const layer = top - r;                       // the last layer is the top row
        const y = HEAD_H + r * cellH;
        const prob = trace.lensProbs[layer][t][0];
        const id = trace.lensIds[layer][t][0];
        const agrees = id === finalId;
        g.fillStyle = css(agrees ? p.pos : p.strong, (agrees ? 0.1 : 0.03) + prob * (agrees ? 0.72 : 0.3));
        g.fillRect(x + 0.5, y + 0.5, CELL_W - 1, cellH - 1);
        if (cellH >= 13) {
          g.font = `${Math.min(12.5, cellH - 3)}px 'Newsreader Variable', serif`;
          g.fillStyle = agrees && prob > 0.55 ? css(p.surface) : css(p.strong, 0.35 + 0.65 * Math.min(1, prob * 1.6));
          const text = visible(trace.vocabulary[id] ?? "");
          g.save();
          g.beginPath();
          g.rect(x + 2, y, CELL_W - 4, cellH);
          g.clip();
          g.fillText(text, x + 4, y + cellH / 2 + 0.5);
          g.restore();
        }
      }
      // token header
      g.font = "11.5px 'Newsreader Variable', serif";
      g.fillStyle = css(t === playhead ? p.strong : p.muted);
      g.save();
      g.beginPath();
      g.rect(x + 2, 0, CELL_W - 4, HEAD_H);
      g.clip();
      g.fillText(visible(trace.tokens[t].text), x + 4, HEAD_H / 2);
      g.restore();
      if (t === playhead) {
        g.strokeStyle = css(p.strong);
        g.lineWidth = 1;
        g.strokeRect(x + 0.5, HEAD_H + 0.5, CELL_W - 1, rows * cellH - 1);
      }
    }
    // layer gutter
    g.fillStyle = css(p.surface);
    g.fillRect(0, 0, GUTTER, size.height);
    g.font = "10px 'JetBrains Mono Variable', monospace";
    g.textAlign = "right";
    const step = Math.max(1, Math.ceil(13 / cellH));
    for (let r = 0; r < rows; r++) {
      const layer = top - r;
      if (layer % step !== 0 && layer !== top) continue;
      g.fillStyle = css(focusLayer !== null && layer === focusLayer + 1 ? p.strong : p.faint);
      g.fillText(layer === 0 ? "emb" : String(layer - 1), GUTTER - 7, HEAD_H + r * cellH + cellH / 2);
    }
    g.textAlign = "left";
  }, [trace, size, scroll, playhead, theme, tokens, rows, cellH, focusLayer]);

  if (!trace) return <Empty />;

  const locate = (event: React.MouseEvent) => {
    const box = scroller.current!.getBoundingClientRect();
    const token = Math.floor((event.clientX - box.left - GUTTER + scroll) / CELL_W);
    const r = Math.floor((event.clientY - box.top - HEAD_H) / cellH);
    if (token < 0 || token >= tokens || r < 0 || r >= rows) return null;
    return { x: event.clientX - box.left, y: event.clientY - box.top, layer: rows - 1 - r, token };
  };

  return (
    <div className="absolute inset-0 px-5 pt-4 pb-3 flex flex-col">
      <div className="flex items-baseline gap-3 mb-2 text-[0.76rem] text-ink-400">
        <span className="label">Logit lens</span>
        <span>The top next-token prediction read at each depth.</span>
        <span className="flex items-center gap-1.5"><span className="w-2.5 h-2.5 rounded-[1px] bg-pos/70" /> agrees with the final layer</span>
      </div>
      <div
        ref={scroller}
        className="relative flex-1 min-h-0 overflow-x-auto overflow-y-hidden"
        onScroll={(event) => setScroll(event.currentTarget.scrollLeft)}
        onMouseMove={(event) => {
          const at = locate(event);
          setTip(at);
          if (at && !trace.streaming) setPlayhead(at.token);
        }}
        onMouseLeave={() => setTip(null)}
        onClick={(event) => {
          const at = locate(event);
          if (at && at.layer > 0) setScope({ layer: at.layer - 1 });
        }}
      >
        <div style={{ width: GUTTER + tokens * CELL_W, height: 1 }} />
        <canvas ref={canvas} className="sticky left-0 top-0 block" style={{ width: size.width, height: size.height, marginTop: -1 }} />
        {tip ? (
          <div
            className="absolute z-10 pointer-events-none px-2.5 py-2 rounded-[3px] bg-ink-50 text-ink-950 shadow-lift"
            style={{ left: Math.min(tip.x + scroll + 14, scroll + size.width - 190), top: Math.min(tip.y + 14, size.height - 130) }}
          >
            <div className="text-[0.68rem] opacity-70 mb-1 num">
              {tip.layer === 0 ? "embedding" : `after layer ${tip.layer - 1}`} · token {tip.token}
            </div>
            {trace.lensIds[tip.layer][tip.token].map((id, k) => (
              <div key={k} className="flex items-baseline gap-3 text-[0.82rem]">
                <span className="font-serif">{visible(trace.vocabulary[id] ?? "")}</span>
                <span className="ml-auto num text-[0.7rem] opacity-75">{(trace.lensProbs[tip.layer][tip.token][k] * 100).toFixed(1)}%</span>
              </div>
            ))}
          </div>
        ) : null}
      </div>
    </div>
  );
}

function Empty() {
  return <div className="absolute inset-0 grid place-items-center text-sm text-ink-500">Trace a prompt to read the lens.</div>;
}
