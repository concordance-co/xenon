import type { StepFamily, StepStatus } from "@/types/api";

/**
 * Status vocabulary. Chrome stays monochrome: finished work is ink, live work
 * is ochre, failure is crimson, and everything not yet done is faint.
 */
export type Tone = "done" | "reused" | "live" | "fail" | "stale" | "wait";

export function statusTone(status: StepStatus | string | null | undefined): Tone {
  switch (status) {
    case "completed":
    case "complete":
      return "done";
    case "reused":
      return "reused";
    case "running":
      return "live";
    case "failed":
    case "error":
      return "fail";
    case "stale":
      return "stale";
    default:
      return "wait";
  }
}

const LABELS: Record<string, string> = {
  completed: "completed", reused: "reused", running: "running", failed: "failed", stale: "stalled",
  blocked: "blocked", pending: "waiting", cancelled: "cancelled",
};

export const statusLabel = (status: string | null | undefined) => (status ? LABELS[status] ?? status : "unknown");

export function statusColorClass(status: StepStatus): string {
  switch (statusTone(status)) {
    case "done":
      return "text-ink-50";
    case "reused":
      return "text-ink-300";
    case "live":
    case "stale":
      return "text-live";
    case "fail":
      return "text-status-fail";
    default:
      return "text-ink-500";
  }
}

export function statusDotClass(status: StepStatus): string {
  switch (statusTone(status)) {
    case "done":
      return "bg-ink-50";
    case "reused":
      return "bg-transparent ring-1 ring-inset ring-ink-300";
    case "live":
      return "bg-live animate-breathe";
    case "stale":
      return "bg-transparent ring-1 ring-inset ring-live";
    case "fail":
      return "bg-status-fail";
    default:
      return "bg-ink-700";
  }
}

export function statusBorderClass(status: StepStatus): string {
  switch (statusTone(status)) {
    case "fail":
      return "border-status-fail/60";
    case "live":
    case "stale":
      return "border-live/60";
    case "done":
      return "border-ink-600";
    default:
      return "border-ink-800";
  }
}

/** Operation family label. Families share one neutral style; the name carries the meaning. */
export function familyAccent(family: StepFamily | null | undefined): { label: string; text: string; bar: string } {
  const label = family === "mechinterp" ? "mech interp" : family ?? "other";
  return { label, text: "text-ink-400", bar: "bg-ink-600" };
}
