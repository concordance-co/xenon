import { describe, it, expect, vi, beforeEach } from "vitest";
import { fireEvent, screen, waitFor } from "@testing-library/react";
import { Routes, Route } from "react-router-dom";
import { RunDetail } from "./RunDetail";
import { renderWithProviders } from "@/test/harness";
import { reportDetailFixture, runDetailFixture, stepDetailFixture } from "@/test/fixtures";
import { api } from "@/lib/api";
import type { RunLive } from "@/types/api";

class ResizeObserverStub {
  observe() {}
  unobserve() {}
  disconnect() {}
}
// eslint-disable-next-line @typescript-eslint/no-explicit-any
(globalThis as any).ResizeObserver = (globalThis as any).ResizeObserver ?? ResizeObserverStub;

const page = () =>
  renderWithProviders(
    <Routes>
      <Route path="/runs/:runId" element={<RunDetail />} />
    </Routes>,
    { initialEntries: ["/runs/run_alpha"] },
  );

const liveFixture: RunLive = {
  run_id: "run_alpha",
  status: "running",
  display_status: "running",
  is_stale: false,
  last_activity_at: "2026-04-14T12:04:30Z",
  started_at: "2026-04-14T12:00:00Z",
  finished_at: null,
  error: null,
  step_counts: { total: 3, completed: 1, failed: 0, running: 1, reused: 0, pending: 1, blocked: 0, other: 0 },
  steps: [
    { step_name: "cap", status: "completed", started_at: "2026-04-14T12:00:01Z", finished_at: "2026-04-14T12:02:00Z" },
    { step_name: "probe", status: "running", started_at: "2026-04-14T12:02:01Z", finished_at: null, stage: "remote_started",
      message: "fitting", metrics: { current: 40, total: 128, unit: "examples" } },
    { step_name: "report", status: "pending", started_at: null, finished_at: null },
  ],
  events: [{ created_at: "2026-04-14T12:04:30Z", step_name: "probe", status: "running", stage: "heartbeat", message: "still fitting" }],
};

describe("RunDetail", () => {
  beforeEach(() => vi.restoreAllMocks());

  it("shows every step on the timeline and opens the inspector for a selected step", async () => {
    vi.spyOn(api, "getRun").mockResolvedValue(runDetailFixture);
    vi.spyOn(api, "getRunLive").mockRejectedValue(new Error("not found"));
    vi.spyOn(api, "getStep").mockResolvedValue(stepDetailFixture);
    page();
    await waitFor(() => expect(screen.getByRole("heading", { name: "demo_wf" })).toBeInTheDocument());
    for (const name of ["cap", "probe", "report"]) expect(screen.getAllByText(name).length).toBeGreaterThan(0);
    // Without live data the page still works from the stored run record.
    expect(screen.getByText("Select a step to inspect it.")).toBeInTheDocument();
    fireEvent.click(screen.getAllByText("cap")[0].closest("button")!);
    await waitFor(() => expect(api.getStep).toHaveBeenCalledWith("run_alpha", "cap"));
  });

  it("overlays live step state, progress counts, and the activity feed", async () => {
    vi.spyOn(api, "getRun").mockResolvedValue(runDetailFixture);
    vi.spyOn(api, "getRunLive").mockResolvedValue(liveFixture);
    page();
    await waitFor(() => expect(screen.getByText("40/128")).toBeInTheDocument());
    expect(screen.getByText(/remote started/)).toBeInTheDocument();
    expect(screen.getByText("still fitting")).toBeInTheDocument();
    expect(screen.getByText(/1 of 3 steps/)).toBeInTheDocument();
    expect(screen.getAllByText("running").length).toBeGreaterThan(0);
  });

  it("explains a stalled run and how to resume it", async () => {
    vi.spyOn(api, "getRun").mockResolvedValue(runDetailFixture);
    vi.spyOn(api, "getRunLive").mockResolvedValue({ ...liveFixture, display_status: "stale", is_stale: true });
    page();
    expect(await screen.findByText(/has probably stopped/)).toBeInTheDocument();
    expect(screen.getByText(/workflow resume --run-id run_alpha/)).toBeInTheDocument();
    expect(screen.getAllByText("stalled").length).toBeGreaterThan(0);
  });

  it("builds a report that is not on this machine, then shows it", async () => {
    vi.spyOn(api, "getRun").mockResolvedValue({
      ...runDetailFixture,
      report: { has_report_step: true, step_name: "report", artifact_id: "a_report", local_available: false, reason: "report output_dir does not exist" },
    });
    vi.spyOn(api, "getRunLive").mockRejectedValue(new Error("not found"));
    vi.spyOn(api, "generateReport").mockResolvedValue({
      run_id: "run_alpha", step_name: "report", artifact_id: "a_report_local",
      report: { ...reportDetailFixture, artifact_id: "a_report_local" },
    });
    vi.spyOn(api, "getReport").mockResolvedValue({ ...reportDetailFixture, artifact_id: "a_report_local" });
    page();
    await waitFor(() => expect(screen.getByRole("heading", { name: "demo_wf" })).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: "Report" }));
    fireEvent.click(await screen.findByRole("button", { name: "Build the report" }));
    await waitFor(() => expect(api.generateReport).toHaveBeenCalledWith("run_alpha", { step_name: "report" }));
    await waitFor(() => expect(screen.getByText("Probe accuracy")).toBeInTheDocument());
  });
});
