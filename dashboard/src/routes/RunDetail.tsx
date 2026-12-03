import { useEffect, useMemo, useRef, useState } from "react";
import { Link, useParams } from "react-router-dom";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ReactFlowProvider } from "reactflow";
import clsx from "clsx";
import { api } from "@/lib/api";
import { formatRelative, formatSeconds } from "@/lib/format";
import { statusLabel, statusTone } from "@/lib/status";
import { useNow } from "@/lib/useNow";
import { Inspector } from "@/components/Inspector";
import { RunGraph } from "@/components/RunGraph";
import { StatusChip, StatusMark } from "@/components/StatusChip";
import { ReportGalleryContent } from "@/routes/ReportGallery";
import type { LiveEvent, LiveStep, RunDetail as RunDetailT, RunLive, RunReportStatus, StepSummary } from "@/types/api";

type Page = "timeline" | "graph" | "report";

const TERMINAL = new Set(["completed", "failed", "cancelled", "stale"]);
const ms = (iso: string | null | undefined) => (iso ? Date.parse(iso) : NaN);

interface Row {
  step: StepSummary;
  live: LiveStep | undefined;
  status: string;
  start: number;
  end: number;
}

/** Progress as a fraction when a step reports counts. */
function progressOf(metrics: Record<string, unknown> | null | undefined): { done: number; total: number; unit: string } | null {
  if (!metrics) return null;
  const number = (key: string) => (typeof metrics[key] === "number" ? (metrics[key] as number) : null);
  const total = number("total") ?? number("total_examples");
  const done = number("current") ?? number("completed_examples");
  if (!total || done === null) return null;
  return { done, total, unit: typeof metrics.unit === "string" ? metrics.unit : "examples" };
}

function Timeline({ rows, selected, onSelect, from, to, now }: { rows: Row[]; selected: string | null; onSelect: (name: string | null) => void; from: number; to: number; now: number }) {
  const span = Math.max(to - from, 1);
  const position = (t: number) => `${Math.min(100, Math.max(0, ((t - from) / span) * 100))}%`;
  return (
    <div className="min-w-0">
      <div className="grid grid-cols-[minmax(11rem,19rem)_minmax(0,1fr)_4.5rem] gap-4 px-6 pb-1.5 label">
        <span>Step</span>
        <span className="flex justify-between">
          <span>start</span>
          <span className="num normal-case tracking-normal">{formatSeconds(span / 1000)}</span>
        </span>
        <span className="text-right">Took</span>
      </div>
      {rows.map((row) => {
        const tone = statusTone(row.status);
        const started = Number.isFinite(row.start);
        // A stalled step is drawn up to the last time it reported.
        const lastHeard = ms(row.live?.last_event_at);
        const end = Number.isFinite(row.end) ? row.end : tone === "live" ? now : tone === "stale" ? (Number.isFinite(lastHeard) ? lastHeard : to) : row.start;
        const progress = tone === "live" ? progressOf(row.live?.metrics) : null;
        const isSelected = selected === row.step.step_name;
        return (
          <button
            key={row.step.step_name}
            type="button"
            onClick={() => onSelect(isSelected ? null : row.step.step_name)}
            aria-pressed={isSelected}
            className={clsx(
              "w-full grid grid-cols-[minmax(11rem,19rem)_minmax(0,1fr)_4.5rem] gap-4 items-center px-6 py-[7px] text-left border-t border-ink-800 transition-colors",
              isSelected ? "bg-ink-850" : "hover:bg-ink-900",
            )}
          >
            <span className="min-w-0">
              <span className="flex items-center gap-2.5 min-w-0">
                <StatusMark status={row.status} />
                <span className={clsx("text-[0.86rem] truncate", tone === "wait" ? "text-ink-400" : "text-ink-50")}>{row.step.step_name}</span>
              </span>
              <span className="block pl-[1.1rem] text-[0.7rem] text-ink-500 truncate">
                {row.step.spec_kind ?? row.step.family ?? "step"}
                {tone === "live" && row.live?.stage ? <span className="text-live"> · {row.live.stage.replace(/_/g, " ")}</span> : null}
                {tone !== "done" && tone !== "live" && tone !== "wait" ? <span> · {statusLabel(row.status)}</span> : null}
                {row.status === "blocked" ? <span> · blocked</span> : null}
              </span>
            </span>
            <span className="relative h-[18px]">
              <span className="absolute inset-x-0 top-1/2 h-px bg-ink-800" />
              {started ? (
                <span
                  className={clsx(
                    "absolute top-[5px] h-2 rounded-[1px] min-w-[3px]",
                    tone === "done" && "bg-ink-50",
                    tone === "reused" && "border border-ink-300",
                    tone === "live" && "bg-live",
                    tone === "fail" && "bg-status-fail",
                    tone === "stale" && "border border-live",
                    tone === "wait" && "bg-ink-700",
                  )}
                  style={{ left: position(row.start), width: `max(3px, calc(${position(end)} - ${position(row.start)}))` }}
                >
                  {progress ? <span className="absolute inset-y-0 left-0 bg-ink-50/45" style={{ width: `${Math.min(100, (progress.done / progress.total) * 100)}%` }} /> : null}
                </span>
              ) : null}
            </span>
            <span className="num text-[0.74rem] text-ink-400 text-right">
              {progress ? `${progress.done}/${progress.total}` : started && end > row.start ? formatSeconds((end - row.start) / 1000) : ""}
            </span>
          </button>
        );
      })}
    </div>
  );
}

function Activity({ events, live }: { events: LiveEvent[]; live: RunLive | undefined }) {
  if (!live) return <p className="px-5 py-4 text-[0.82rem] text-ink-500">Select a step to inspect it.</p>;
  return (
    <div className="px-5 py-4">
      <h2 className="label mb-2">Activity</h2>
      {live.is_stale ? (
        <p className="mb-3 text-[0.8rem] leading-relaxed text-live">
          Nothing has reported since {formatRelative(live.last_activity_at)}.{" "}
          {live.progress_available === false
            ? "This run has no heartbeat files, so a long step can look the same as a stopped one."
            : "The process that started this run has probably stopped."}{" "}
          Resume it with{" "}
          <span className="num">workflow resume --run-id {live.run_id}</span>.
        </p>
      ) : null}
      {events.length ? (
        <ol>
          {events.map((event, index) => (
            <li key={index} className="grid grid-cols-[3.6rem_minmax(0,1fr)] gap-3 py-[5px] border-t border-ink-800 first:border-t-0 text-[0.78rem]">
              <time className="num text-ink-500" title={event.created_at}>
                {new Date(event.created_at).toLocaleTimeString(undefined, { hour: "2-digit", minute: "2-digit", second: "2-digit", hour12: false })}
              </time>
              <span className="min-w-0">
                <span className="text-ink-100">{event.step_name ?? "workflow"}</span>{" "}
                <span className={clsx(statusTone(event.status) === "fail" ? "text-status-fail" : "text-ink-400")}>{(event.stage ?? event.status ?? "").replace(/_/g, " ")}</span>
                {event.message ? <span className="block text-ink-500 break-words">{event.message}</span> : null}
              </span>
            </li>
          ))}
        </ol>
      ) : (
        <p className="text-[0.8rem] text-ink-500">No progress events were recorded for this run. Select a step to inspect it.</p>
      )}
    </div>
  );
}

function reportState(detail: RunDetailT): RunReportStatus {
  if (detail.report) return detail.report;
  const step = detail.steps.find((s) => s.family === "report" || s.spec_kind === "report");
  return { has_report_step: !!step, step_name: step?.step_name ?? null, artifact_id: step?.artifact_id ?? null, local_available: false, reason: null };
}

function ReportPanel({ runId, report }: { runId: string; report: RunReportStatus }) {
  const client = useQueryClient();
  const [generated, setGenerated] = useState<string | null>(null);
  const generate = useMutation({
    mutationFn: () => api.generateReport(runId, { step_name: report.step_name ?? undefined }),
    onSuccess: async (data) => {
      client.setQueryData(["report", data.artifact_id], data.report);
      setGenerated(data.artifact_id);
      await client.invalidateQueries({ predicate: (q) => q.queryKey.includes(runId) || q.queryKey[0] === "runs" });
    },
  });
  const artifactId = generated ?? (report.local_available ? report.artifact_id : null);
  if (artifactId) return <ReportGalleryContent runId={runId} artifactId={artifactId} embedded />;
  return (
    <div className="max-w-xl px-8 py-10">
      <h2 className="font-serif text-2xl text-ink-50">The report is not on this machine</h2>
      <p className="mt-2 text-[0.88rem] leading-relaxed text-ink-400">
        This run has a report step, <span className="num text-ink-200">{report.step_name}</span>, but its output directory is not readable here.
        Building it runs the report step locally from the stored results. No model runs again.
      </p>
      {report.reason ? <p className="mt-2 text-[0.8rem] text-ink-500">{report.reason}</p> : null}
      {generate.error ? <p className="mt-3 text-[0.82rem] text-status-fail">{(generate.error as Error).message}</p> : null}
      <button type="button" className="btn-solid mt-5" disabled={generate.isPending} onClick={() => generate.mutate()}>
        {generate.isPending ? "Building…" : "Build the report"}
      </button>
    </div>
  );
}

export function RunDetail() {
  const { runId = "" } = useParams();
  const client = useQueryClient();
  const [selected, setSelected] = useState<string | null>(null);
  const [page, setPage] = useState<Page>("timeline");
  useEffect(() => {
    setSelected(null);
    setPage("timeline");
  }, [runId]);

  const detailQuery = useQuery({ queryKey: ["run", runId], queryFn: () => api.getRun(runId) });
  const liveQuery = useQuery({
    queryKey: ["run-live", runId],
    queryFn: () => api.getRunLive(runId),
    retry: false,
    // Poll while the run can still change.
    refetchInterval: (q) => (q.state.data && !TERMINAL.has(q.state.data.display_status) ? 3000 : false),
  });
  const detail = detailQuery.data;
  const live = liveQuery.data;

  // Step records gain artifacts when they finish; reload the run when that count moves.
  const finished = live ? live.steps.filter((s) => s.finished_at).length : -1;
  const lastFinished = useRef(finished);
  useEffect(() => {
    if (lastFinished.current >= 0 && finished !== lastFinished.current) void client.invalidateQueries({ queryKey: ["run", runId] });
    lastFinished.current = finished;
  }, [finished, runId, client]);

  const status = live?.display_status ?? detail?.run.display_status ?? detail?.run.status ?? "pending";
  const running = status === "running";
  const now = useNow(running ? 1000 : null);

  const rows = useMemo<Row[]>(() => {
    if (!detail) return [];
    const byName = new Map(live?.steps.map((s) => [s.step_name, s]));
    return detail.steps.map((step) => {
      const liveStep = byName.get(step.step_name);
      return {
        step,
        live: liveStep,
        status: liveStep?.display_status ?? liveStep?.status ?? step.display_status ?? step.status,
        start: ms(liveStep?.started_at ?? step.started_at),
        end: ms(liveStep?.finished_at ?? step.finished_at),
      };
    });
  }, [detail, live]);

  if (detailQuery.isLoading) return <div className="p-8 text-sm text-ink-500">Reading the run…</div>;
  if (detailQuery.error || !detail)
    return (
      <div className="p-8 text-sm text-status-fail">
        Could not read run {runId}: {(detailQuery.error as Error | null)?.message ?? "no data"}{" "}
        <Link to="/runs" className="link text-ink-200">Back to runs</Link>
      </div>
    );

  const run = detail.run;
  const from = ms(live?.started_at ?? run.started_at);
  const finishedAt = ms(live?.finished_at ?? run.finished_at);
  const lastActivity = ms(live?.last_activity_at ?? run.last_activity_at);
  const to = Number.isFinite(finishedAt) ? finishedAt : running ? now : Math.max(...rows.map((r) => (Number.isFinite(r.end) ? r.end : r.start)).filter(Number.isFinite), Number.isFinite(lastActivity) ? lastActivity : from, from + 1000);
  const report = reportState(detail);
  const error = live?.error ?? run.error;
  const counts = live?.step_counts ?? run.step_counts;
  const done = counts.completed + counts.reused;

  return (
    <div className="h-full flex flex-col min-h-0">
      <header className="px-6 pt-5 pb-4 border-b border-ink-800">
        <Link to="/runs" className="text-[0.76rem] text-ink-500 hover:text-ink-50 transition-colors">← Runs</Link>
        <div className="mt-1 flex items-end gap-5 flex-wrap">
          <h1 className="font-serif text-[2rem] leading-[1.1] tracking-[-0.015em] text-ink-50">{run.workflow_name ?? "untitled workflow"}</h1>
          <span className="pb-1.5"><StatusChip status={status} /></span>
          <span className="pb-1.5 text-[0.8rem] text-ink-400 num">
            {done} of {counts.total} steps
            {counts.failed ? ` · ${counts.failed} failed` : ""} · {formatSeconds(Math.max(0, to - from) / 1000)} · started {formatRelative(run.started_at)}
          </span>
          <span className="pb-1.5 num text-[0.72rem] text-ink-500 select-all">{run.run_id}</span>
          <div className="ml-auto pb-0.5 seg" role="group" aria-label="Run view">
            <button type="button" aria-pressed={page === "timeline"} onClick={() => setPage("timeline")}>Timeline</button>
            <button type="button" aria-pressed={page === "graph"} onClick={() => setPage("graph")}>Graph</button>
            {report.has_report_step ? <button type="button" aria-pressed={page === "report"} onClick={() => setPage("report")}>Report</button> : null}
          </div>
        </div>
        {error ? <pre className="mt-3 max-h-24 overflow-auto whitespace-pre-wrap font-mono text-[0.74rem] leading-relaxed text-status-fail">{error}</pre> : null}
      </header>

      {page === "report" ? (
        <div className="flex-1 min-h-0 overflow-auto"><ReportPanel runId={run.run_id} report={report} /></div>
      ) : (
        <div className="flex-1 min-h-0 grid grid-cols-[minmax(0,1fr)_minmax(22rem,32%)]">
          <div className="min-h-0 overflow-auto relative">
            {page === "timeline" ? (
              <div className="py-4"><Timeline rows={rows} selected={selected} onSelect={setSelected} from={from} to={to} now={now} /></div>
            ) : (
              <div className="absolute inset-0">
                <ReactFlowProvider>
                  <RunGraph nodes={detail.nodes} edges={detail.edges} selected={selected} onSelect={(id) => setSelected(id === selected ? null : id)} />
                </ReactFlowProvider>
              </div>
            )}
          </div>
          <aside className="min-h-0 overflow-auto border-l border-ink-800 flex flex-col">
            {selected ? <Inspector detail={detail} selectedStep={selected} onSelectStep={setSelected} /> : <Activity events={live?.events ?? []} live={live} />}
          </aside>
        </div>
      )}
    </div>
  );
}
