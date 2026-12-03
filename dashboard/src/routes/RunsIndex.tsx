import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import { useQuery } from "@tanstack/react-query";
import clsx from "clsx";
import { api } from "@/lib/api";
import { formatDuration, formatRelative, formatSeconds, shortHash, truncate } from "@/lib/format";
import { statusLabel, statusTone } from "@/lib/status";
import { StatusMark } from "@/components/StatusChip";
import { useNow } from "@/lib/useNow";
import type { RunSummary, StepCounts } from "@/types/api";

type Filter = "all" | "live" | "failed" | "completed";

export const shownStatus = (run: RunSummary) => run.display_status ?? run.status;
export const isLive = (run: RunSummary) => shownStatus(run) === "running";

const SEGMENTS: Array<{ key: keyof StepCounts; className: string }> = [
  { key: "completed", className: "bg-ink-50" },
  { key: "reused", className: "bg-ink-400" },
  { key: "running", className: "bg-live" },
  { key: "failed", className: "bg-status-fail" },
];

/** Step progress as one thin bar. The unfilled part is work not done. */
export function StepBar({ counts, className }: { counts: StepCounts; className?: string }) {
  const total = Math.max(counts.total, 1);
  return (
    <span className={clsx("flex h-[5px] overflow-hidden rounded-[1px] bg-ink-800", className)} aria-hidden>
      {SEGMENTS.map((segment) =>
        counts[segment.key] ? <span key={segment.key} className={segment.className} style={{ width: `${((counts[segment.key] as number) / total) * 100}%` }} /> : null,
      )}
    </span>
  );
}

function dayLabel(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return "Undated";
  const today = new Date();
  const days = Math.round((new Date(today.toDateString()).getTime() - new Date(date.toDateString()).getTime()) / 86_400_000);
  if (days === 0) return "Today";
  if (days === 1) return "Yesterday";
  return date.toLocaleDateString(undefined, { month: "long", day: "numeric", year: date.getFullYear() === today.getFullYear() ? undefined : "numeric" });
}

const clock = (iso: string) => {
  const date = new Date(iso);
  return Number.isNaN(date.getTime()) ? "" : date.toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", hour12: false });
};

/** What the running step of a live run is doing, from its latest progress event. */
function useCurrentWork(runId: string): string | null {
  const live = useQuery({ queryKey: ["run-live", runId], queryFn: () => api.getRunLive(runId), refetchInterval: 4000, retry: false }).data;
  const step = live?.steps.find((s) => (s.display_status ?? s.status) === "running");
  if (!step) return null;
  const m = step.metrics ?? {};
  const total = typeof m.total === "number" ? m.total : typeof m.total_examples === "number" ? m.total_examples : null;
  const current = typeof m.current === "number" ? m.current : typeof m.completed_examples === "number" ? m.completed_examples : null;
  const stage = step.stage && step.stage !== "heartbeat" ? step.stage.replace(/_/g, " ") : null;
  return [step.step_name, stage, total && current !== null ? `${current}/${total}` : null].filter(Boolean).join(" · ");
}

function LiveRow({ run, now }: { run: RunSummary; now: number }) {
  const done = run.step_counts.completed + run.step_counts.reused;
  const work = useCurrentWork(run.run_id);
  return (
    <Link to={`/runs/${run.run_id}`} className="group grid grid-cols-[minmax(0,1fr)_14rem_6rem] items-center gap-6 py-3.5 border-t border-ink-800 first:border-t-0">
      <span className="flex items-baseline gap-3 min-w-0">
        <span className="w-2 h-2 rounded-full bg-live animate-breathe shrink-0 translate-y-[-1px]" />
        <span className="min-w-0">
          <span className="block font-serif text-[1.35rem] leading-tight text-ink-50 truncate group-hover:underline decoration-ink-600 underline-offset-4">{run.workflow_name ?? "untitled workflow"}</span>
          {work ? <span className="block mt-0.5 text-[0.76rem] text-ink-400 truncate">{work}</span> : null}
        </span>
      </span>
      <span>
        <StepBar counts={run.step_counts} />
        <span className="mt-1 block text-[0.72rem] text-ink-400 num">
          {done} of {run.step_counts.total} steps{run.step_counts.failed ? ` · ${run.step_counts.failed} failed` : ""}
        </span>
      </span>
      <span className="text-right num text-[0.8rem] text-ink-200">{formatSeconds(Math.max(0, now - Date.parse(run.started_at)) / 1000)}</span>
    </Link>
  );
}

function LedgerRow({ run }: { run: RunSummary }) {
  const status = shownStatus(run);
  const tone = statusTone(status);
  return (
    <Link to={`/runs/${run.run_id}`} className="group grid grid-cols-[1rem_minmax(0,1fr)_9rem_4.5rem_3.2rem] items-center gap-4 py-[9px] border-t border-ink-800 hover:bg-ink-900 -mx-3 px-3 rounded-[2px] transition-colors">
      <StatusMark status={status} />
      <span className="min-w-0">
        <span className="flex items-baseline gap-2.5 min-w-0">
          <span className={clsx("text-[0.92rem] truncate", tone === "wait" ? "text-ink-300" : "text-ink-50")}>{run.workflow_name ?? "untitled workflow"}</span>
          <span className="num text-[0.68rem] text-ink-500 shrink-0">{shortHash(run.run_id.replace(/^wr_/, ""), 8)}</span>
          {tone === "stale" ? <span className="text-[0.72rem] text-live shrink-0">stalled, last heard {formatRelative(run.last_activity_at ?? run.started_at)}</span> : null}
          {tone === "fail" && run.error ? <span className="text-[0.72rem] text-status-fail truncate">{truncate(run.error.split("\n")[0], 90)}</span> : null}
        </span>
      </span>
      <span className="flex items-center gap-2">
        <StepBar counts={run.step_counts} className="flex-1" />
        <span className="num text-[0.68rem] text-ink-500 w-6 text-right">{run.step_counts.total}</span>
      </span>
      <span className="num text-[0.74rem] text-ink-400 text-right">{run.finished_at ? formatDuration(run.started_at, run.finished_at) : statusLabel(status)}</span>
      <span className="num text-[0.74rem] text-ink-500 text-right">{clock(run.started_at)}</span>
    </Link>
  );
}

export function RunsIndex() {
  const [filter, setFilter] = useState<Filter>("all");
  const [search, setSearch] = useState("");
  const [limit, setLimit] = useState(200);
  const query = useQuery({
    queryKey: ["runs", limit],
    queryFn: () => api.listRuns({ limit }),
    // Poll quickly while something is alive, slowly otherwise.
    refetchInterval: (q) => (q.state.data?.runs.some(isLive) ? 4000 : 20_000),
    refetchIntervalInBackground: false,
  });
  const runs = query.data?.runs ?? [];
  const live = useMemo(() => runs.filter(isLive), [runs]);
  const now = useNow(live.length ? 1000 : null);

  const ledger = useMemo(() => {
    const needle = search.trim().toLowerCase();
    return runs.filter((run) => {
      const status = shownStatus(run);
      // Live runs have their own section above the ledger.
      if (status === "running") return false;
      if (filter === "failed" && !(status === "failed" || status === "stale")) return false;
      if (filter === "completed" && status !== "completed") return false;
      return !needle || (run.workflow_name ?? "").toLowerCase().includes(needle) || run.run_id.toLowerCase().includes(needle);
    });
  }, [runs, filter, search]);

  const days = useMemo(() => {
    const groups: Array<{ label: string; runs: RunSummary[] }> = [];
    for (const run of ledger) {
      const label = dayLabel(run.started_at);
      const last = groups[groups.length - 1];
      if (last && last.label === label) last.runs.push(run);
      else groups.push({ label, runs: [run] });
    }
    return groups;
  }, [ledger]);

  const total = query.data?.total ?? runs.length;
  return (
    <div className="h-full overflow-y-auto">
      <div className="max-w-[68rem] mx-auto px-8 pt-10 pb-20">
        <header className="flex items-end gap-6">
          <h1 className="font-serif text-[2.6rem] leading-none tracking-[-0.02em] text-ink-50">Runs</h1>
          <span className="pb-1 text-[0.8rem] text-ink-500 num">{query.isLoading ? "" : `${total} recorded`}</span>
          <div className="ml-auto flex items-center gap-3 pb-0.5">
            <input value={search} onChange={(event) => setSearch(event.target.value)} placeholder="Find a workflow or run id" className="input w-56" aria-label="Find a workflow or run id" />
            <div className="seg" role="group" aria-label="Filter runs">
              {(["all", "live", "failed", "completed"] as Filter[]).map((f) => (
                <button key={f} type="button" aria-pressed={filter === f} onClick={() => setFilter(f)} className="capitalize">
                  {f}
                </button>
              ))}
            </div>
          </div>
        </header>

        {query.data?.warnings?.length ? <p className="mt-4 text-[0.8rem] text-live">{query.data.warnings.join(" ")}</p> : null}
        {query.error ? <p className="mt-8 text-sm text-status-fail">Could not read the catalog: {(query.error as Error).message}</p> : null}

        <section className="mt-9" aria-label="Running now">
          <h2 className="label mb-1">Now</h2>
          {live.length ? (
            <div className="border-y border-ink-800">
              {live.map((run) => (
                <LiveRow key={run.run_id} run={run} now={now} />
              ))}
            </div>
          ) : (
            <p className="py-3 border-y border-ink-800 text-[0.9rem] text-ink-500">{query.isLoading ? "Reading the catalog…" : "Nothing is running."}</p>
          )}
        </section>

        {(filter === "live" ? [] : days).map((day) => (
          <section key={day.label} className="mt-9 animate-rise">
            <h2 className="label mb-1 flex items-baseline gap-2">
              {day.label}
              <span className="num text-ink-600 normal-case tracking-normal">{day.runs.length}</span>
            </h2>
            <div className="border-b border-ink-800">
              {day.runs.map((run) => (
                <LedgerRow key={run.run_id} run={run} />
              ))}
            </div>
          </section>
        ))}

        {!query.isLoading && !ledger.length && runs.length && filter !== "live" ? <p className="mt-10 text-[0.9rem] text-ink-500">No run matches this filter.</p> : null}
        {!query.isLoading && !runs.length && !query.error ? (
          <div className="mt-10 max-w-md text-[0.9rem] leading-relaxed text-ink-400">
            <p className="font-serif text-xl text-ink-50 mb-1.5">No runs yet</p>
            <p>
              Start one with <span className="num text-ink-200">python -m pipelines_v2.cli workflow run --file workflow.py</span>. It appears here as soon as its first step starts.
            </p>
          </div>
        ) : null}
        {runs.length >= limit && total > runs.length ? (
          <button type="button" className="btn mt-8" onClick={() => setLimit(limit + 300)}>
            Show older runs
          </button>
        ) : null}
      </div>
    </div>
  );
}
