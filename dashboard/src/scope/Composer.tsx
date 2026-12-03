import { useEffect, useRef } from "react";
import clsx from "clsx";
import { runGenerate, runTrace, setPrompt, setScope, stop, useScope } from "./store";
import type { LiveModelInfo } from "./types";

/** Prompt entry. Trace reads the prompt once; Generate continues it. */
export function Composer({ model }: { model: LiveModelInfo }) {
  const prompt = useScope((s) => s.prompt);
  const busy = useScope((s) => s.busy);
  const chat = useScope((s) => s.chat);
  const maxNew = useScope((s) => s.maxNew);
  const temperature = useScope((s) => s.temperature);
  const steering = useScope((s) => Object.values(s.edits).some((e) => e.on));
  const area = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    const el = area.current;
    if (!el) return;
    el.style.height = "0px";
    el.style.height = `${Math.min(el.scrollHeight, 132)}px`;
  }, [prompt]);

  return (
    <div className="px-5 pt-3 pb-2.5">
      <textarea
        ref={area}
        value={prompt}
        onChange={(event) => setPrompt(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) {
            event.preventDefault();
            void (event.shiftKey ? runTrace() : runGenerate());
          }
        }}
        placeholder="Write a prompt…"
        spellCheck={false}
        rows={1}
        className="w-full resize-none bg-transparent font-serif text-[1.18rem] leading-[1.5] text-ink-50 placeholder:text-ink-500 focus:outline-none"
      />
      <div className="mt-1.5 flex items-center gap-3 text-[0.76rem] text-ink-400">
        {busy === "generating" ? (
          <button type="button" className="btn" onClick={stop}>
            Stop
          </button>
        ) : (
          <button type="button" className="btn-solid" disabled={busy !== "idle" || !prompt.trim()} onClick={() => void runGenerate()}>
            {steering ? "Generate, steered" : "Generate"} <span className="opacity-60 num">⌘↵</span>
          </button>
        )}
        <button type="button" className="btn" disabled={busy !== "idle" || !prompt.trim()} onClick={() => void runTrace()} title="Read the prompt without generating (⌘⇧↵)">
          {busy === "tracing" ? "Tracing…" : "Trace prompt"}
        </button>
        <span className="w-px h-4 bg-ink-800" />
        <label className="flex items-center gap-1.5">
          <span>tokens</span>
          <input
            type="number"
            min={1}
            max={1024}
            value={maxNew}
            onChange={(event) => setScope({ maxNew: Math.max(1, Math.min(1024, Number(event.target.value) || 1)) })}
            className="input w-16 num"
          />
        </label>
        <label className="flex items-center gap-1.5">
          <span>temperature</span>
          <input
            type="number"
            min={0}
            max={5}
            step={0.1}
            value={temperature}
            onChange={(event) => setScope({ temperature: Math.max(0, Math.min(5, Number(event.target.value) || 0)) })}
            className="input w-16 num"
          />
        </label>
        {model.chat_template ? (
          <label className={clsx("flex items-center gap-1.5 cursor-pointer select-none", chat && "text-ink-50")}>
            <input type="checkbox" checked={chat} onChange={(event) => setScope({ chat: event.target.checked })} className="accent-[oklch(var(--ink-50))]" />
            <span>chat template</span>
          </label>
        ) : null}
      </div>
    </div>
  );
}
