import { describe, it, expect, vi, beforeEach } from "vitest";
import { screen, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { RunsIndex } from "./RunsIndex";
import { renderWithProviders } from "@/test/harness";
import { runsFixture } from "@/test/fixtures";
import { api } from "@/lib/api";
import type { RunsResponse } from "@/types/api";

const withLive: RunsResponse = {
  total: 4,
  runs: [
    { ...runsFixture.runs[0], run_id: "run_live", workflow_name: "live_wf", status: "running", display_status: "running", finished_at: null,
      step_counts: { total: 4, completed: 1, failed: 0, running: 1, reused: 0, pending: 2, other: 0 } },
    { ...runsFixture.runs[0], run_id: "run_stuck", workflow_name: "stuck_wf", status: "running", display_status: "stale", is_stale: true,
      finished_at: null, last_activity_at: "2026-04-14T12:01:00Z" },
    ...runsFixture.runs,
  ],
};

describe("RunsIndex", () => {
  beforeEach(() => vi.restoreAllMocks());

  it("lists each run with its outcome and links to the run", async () => {
    vi.spyOn(api, "listRuns").mockResolvedValue(runsFixture);
    renderWithProviders(<RunsIndex />);
    await waitFor(() => expect(screen.getAllByText("demo_wf")).toHaveLength(2));
    expect(screen.getByText("Nothing is running.")).toBeInTheDocument();
    expect(screen.getByText(/out of memory/)).toBeInTheDocument();
    expect(screen.getByText("5m 0s")).toBeInTheDocument();
    const links = screen.getAllByRole("link").map((a) => a.getAttribute("href"));
    expect(links).toEqual(expect.arrayContaining(["/runs/run_alpha", "/runs/run_beta"]));
  });

  it("separates a live run from a stalled one that still says running", async () => {
    vi.spyOn(api, "listRuns").mockResolvedValue(withLive);
    vi.spyOn(api, "getRunLive").mockResolvedValue({
      run_id: "run_live", status: "running", display_status: "running", is_stale: false, last_activity_at: null,
      started_at: "2026-04-14T12:00:00Z", finished_at: null, error: null, step_counts: withLive.runs[0].step_counts, events: [],
      steps: [{ step_name: "probe", status: "running", started_at: null, finished_at: null, stage: "remote_started", metrics: { current: 40, total: 128 } }],
    });
    renderWithProviders(<RunsIndex />);
    await screen.findByText("live_wf");
    const now = screen.getByRole("region", { name: "Running now" });
    expect(within(now).getByText("live_wf")).toBeInTheDocument();
    expect(within(now).getByText(/1 of 4 steps/)).toBeInTheDocument();
    expect(await within(now).findByText("probe · remote started · 40/128")).toBeInTheDocument();
    // A stale run is not shown as alive.
    expect(within(now).queryByText("stuck_wf")).not.toBeInTheDocument();
    expect(screen.getByText(/stalled, last heard/)).toBeInTheDocument();
    expect(screen.getByText("4 recorded")).toBeInTheDocument();
  });

  it("filters the ledger by outcome and by name", async () => {
    vi.spyOn(api, "listRuns").mockResolvedValue(withLive);
    renderWithProviders(<RunsIndex />);
    await screen.findByText("stuck_wf");
    await userEvent.click(screen.getByRole("button", { name: "failed" }));
    // Stalled runs count as failures to look at.
    expect(screen.getByText("stuck_wf")).toBeInTheDocument();
    expect(screen.getByText(/out of memory/)).toBeInTheDocument();
    expect(screen.queryByText("5m 0s")).not.toBeInTheDocument();
    await userEvent.click(screen.getByRole("button", { name: "all" }));
    await userEvent.type(screen.getByLabelText("Find a workflow or run id"), "run_beta");
    expect(screen.getAllByText("demo_wf")).toHaveLength(1);
  });
});
