"""Run-observability tests for the dashboard backend.

Each section covers one behavior the run pages depend on: liveness of
`running` runs, the pollable live endpoint, step-count denominators, payload
stripping, the artifact manifest index, the lightweight run list, cache
validity, step families, availability flags, label previews, cache thread
safety, and side effects / exposure.

All tests use temporary catalogs. No Postgres, Modal, or network.
"""

from __future__ import annotations

import logging
import json
import os
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from pipelines_v2.dashboard.catalog import DashboardCatalog
from pipelines_v2.storage.artifacts import ArtifactManifest
from pipelines_v2.storage.composite import CompositeCatalog
from pipelines_v2.storage.local import FileCatalog
from pipelines_v2.workflow.progress import FileWorkflowProgressStore, WorkflowProgressEvent
from pipelines_v2.workflow.records import WorkflowRunRecord, WorkflowStepRecord

pytest.importorskip("fastapi")


@pytest.fixture(autouse=True)
def _no_real_postgres(monkeypatch):
    """Keep every test in this file off the configured Postgres catalog.

    `xenon.toml` names a Postgres env var, and the CLI entry point loads
    `.env`. Without this guard an app built without an explicit catalog would
    connect to the real database.
    """
    from pipelines_v2.core.config import load_workspace_config
    from pipelines_v2.dashboard import __main__ as cli
    from pipelines_v2.dashboard import catalog as catalog_module

    config = load_workspace_config()
    for name in {config.dashboard_catalog_postgres_env(), config.catalog_postgres_env, "XENON_NEON_DATABASE_URL"}:
        if name:
            monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(cli, "load_dotenv_if_present", lambda *a, **k: None)

    def refuse(conninfo):
        if conninfo:
            pytest.fail("a test tried to open a real Postgres connection pool")
        return None

    monkeypatch.setattr(catalog_module, "build_pg", refuse)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _iso(delta_seconds: float = 0.0) -> str:
    return (datetime.now(timezone.utc) + timedelta(seconds=delta_seconds)).isoformat()


def _step(name: str, kind: str, depends_on: list[str] | None = None, **spec: Any) -> dict[str, Any]:
    return {"name": name, "runner": "r", "spec": {"kind": kind, **spec}, "depends_on": depends_on or []}


def _payload(steps: list[dict[str, Any]], name: str = "demo") -> dict[str, Any]:
    return {"kind": "workflow", "schema_version": 1, "name": name, "steps": steps}


def _run(
    run_id: str,
    payload: dict[str, Any],
    *,
    status: str = "completed",
    started_at: str = "2026-04-15T00:00:00+00:00",
    finished_at: str | None = None,
    error: str | None = None,
) -> WorkflowRunRecord:
    return WorkflowRunRecord(
        run_id=run_id,
        workflow_name=payload.get("name"),
        workflow_hash="wh_" + run_id,
        workflow_spec_hash="wsh_" + run_id,
        workflow_payload=payload,
        status=status,
        started_at=started_at,
        finished_at=finished_at,
        error=error,
    )


def _step_record(
    run_id: str,
    index: int,
    name: str,
    *,
    status: str = "completed",
    artifact_id: str | None = None,
    artifact_kind: str | None = None,
    started_at: str | None = "2026-04-15T00:00:00+00:00",
    finished_at: str | None = "2026-04-15T00:01:00+00:00",
) -> WorkflowStepRecord:
    return WorkflowStepRecord(
        run_id=run_id,
        workflow_hash="wh_" + run_id,
        workflow_step_key=f"wh_{run_id}.{name}",
        step_name=name,
        step_index=index,
        runner="r",
        status=status,
        step_semantic_hash="ss_" + name,
        step_spec_hash="sp_" + name,
        artifact_id=artifact_id,
        artifact_kind=artifact_kind,
        started_at=started_at,
        finished_at=finished_at,
    )


def _manifest(
    artifact_id: str,
    *,
    kind: str = "probe",
    run_id: str | None = None,
    step_name: str | None = None,
    created_at: str = "2026-04-15T00:00:30+00:00",
    storage_refs: dict[str, Any] | None = None,
    metadata: dict[str, Any] | None = None,
    example_coverage: dict[str, Any] | None = None,
) -> ArtifactManifest:
    context: dict[str, Any] = {}
    if run_id is not None and step_name is not None:
        context = {"run_id": run_id, "workflow_step_key": f"wh_{run_id}.{step_name}", "step_name": step_name}
    return ArtifactManifest.from_dict(
        {
            "artifact_id": artifact_id,
            "artifact_kind": kind,
            "schema_version": 1,
            "operation_spec_hash": "h",
            "operation_semantic_hash": "h",
            "created_at": created_at,
            "engine": {},
            "runner": {},
            "input_artifact_refs": [],
            "example_coverage": example_coverage or {},
            "storage_refs": storage_refs or {},
            "metadata": metadata or {},
            "workflow_context": context,
        }
    )


def _dash(root: Path, *, pg: Any = None, warnings: tuple[str, ...] = ()) -> DashboardCatalog:
    local = FileCatalog(root=root)
    composite = CompositeCatalog(catalogs=(local,))
    return DashboardCatalog(
        local=local, composite=composite, raw=composite, local_root=root, postgres_env=None, pg=pg, warnings=warnings
    )


def _client(dash: DashboardCatalog, **kwargs: Any):
    from fastapi.testclient import TestClient

    from pipelines_v2.dashboard.server import create_app

    app = create_app(catalog=dash, **kwargs)
    return TestClient(app), app


def _progress(root: Path, run_id: str, *, step: str | None, status: str, stage: str, created_at: str, **extra: Any) -> None:
    FileWorkflowProgressStore(root).record_event(
        WorkflowProgressEvent(
            run_id=run_id,
            workflow_name="demo",
            status=status,
            stage=stage,
            created_at=created_at,
            step_name=step,
            **extra,
        )
    )


def _tree(root: Path) -> dict[str, tuple[int, int]]:
    """Every path under `root` with its size and mtime."""
    out: dict[str, tuple[int, int]] = {}
    for path in sorted(root.rglob("*")):
        stat = path.stat()
        out[str(path.relative_to(root))] = (stat.st_size if path.is_file() else -1, stat.st_mtime_ns)
    return out


def _trust_fresh_files(monkeypatch) -> None:
    """Let caches trust files written moments ago (tests write then read)."""
    from pipelines_v2.dashboard import caching

    monkeypatch.setattr(caching, "RACY_WINDOW_NS", 0)


def _seed_running_run(root: Path, run_id: str = "run_live", *, started_at: str | None = None) -> FileCatalog:
    local = FileCatalog(root=root)
    payload = _payload(
        [
            _step("cap", "capture"),
            _step("probe", "probe", ["cap"]),
            _step("report", "report", ["probe"]),
        ]
    )
    local.record_workflow_run(_run(run_id, payload, status="running", started_at=started_at or _iso(-3600)))
    local.record_workflow_step(_step_record(run_id, 0, "cap", started_at=_iso(-3500), finished_at=_iso(-3400)))
    local.record_workflow_step(_step_record(run_id, 1, "probe", status="running", started_at=_iso(-3400), finished_at=None))
    return local


# ---------------------------------------------------------------------------
# 1. Stale "running" runs
# ---------------------------------------------------------------------------


def test_running_run_without_recent_activity_is_stale(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    _seed_running_run(root)
    last_heartbeat = _iso(-600)
    _progress(root, "run_live", step=None, status="running", stage="started", created_at=_iso(-3600))
    _progress(root, "run_live", step="probe", status="running", stage="heartbeat", created_at=last_heartbeat)
    client, _app = _client(_dash(root))

    row = client.get("/api/runs").json()["runs"][0]
    assert row["status"] == "running", "the stored status is kept"
    assert row["display_status"] == "stale"
    assert row["is_stale"] is True
    assert row["last_activity_at"] == last_heartbeat
    assert row["last_activity_source"] == "progress"

    detail = client.get("/api/runs/run_live").json()
    assert detail["run"]["display_status"] == "stale"
    assert detail["run"]["is_stale"] is True
    assert detail["run"]["last_activity_at"] == last_heartbeat
    steps = {step["step_name"]: step for step in detail["steps"]}
    assert (steps["probe"]["status"], steps["probe"]["display_status"]) == ("running", "stale")
    assert (steps["cap"]["status"], steps["cap"]["display_status"]) == ("completed", "completed")
    assert (steps["report"]["status"], steps["report"]["display_status"]) == ("pending", "pending")
    nodes = {node["id"]: node for node in detail["nodes"]}
    assert nodes["probe"]["display_status"] == "stale"

    step_detail = client.get("/api/runs/run_live/steps/probe").json()
    assert step_detail["step"]["display_status"] == "stale"


def test_running_run_with_recent_heartbeat_is_live(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    _seed_running_run(root)
    _progress(root, "run_live", step="probe", status="running", stage="heartbeat", created_at=_iso(-20))
    client, _app = _client(_dash(root))

    row = client.get("/api/runs").json()["runs"][0]
    assert (row["status"], row["display_status"], row["is_stale"]) == ("running", "running", False)
    detail = client.get("/api/runs/run_live").json()
    steps = {step["step_name"]: step for step in detail["steps"]}
    assert steps["probe"]["display_status"] == "running"


def test_stale_threshold_is_configurable(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    _seed_running_run(root)
    _progress(root, "run_live", step="probe", status="running", stage="heartbeat", created_at=_iso(-20))
    client, _app = _client(_dash(root), stale_after_seconds=5.0)
    assert client.get("/api/runs").json()["runs"][0]["display_status"] == "stale"
    assert client.get("/api/runs/run_live/live").json()["stale_after_seconds"] == 5.0


def test_liveness_falls_back_to_step_records_then_started_at(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    payload = _payload([_step("cap", "capture")])
    # No progress files: activity comes from the newest step-record timestamp.
    local.record_workflow_run(_run("run_old", payload, status="running", started_at="2026-04-15T17:25:14+00:00"))
    local.record_workflow_step(
        _step_record("run_old", 0, "cap", status="running", started_at="2026-04-15T17:25:15+00:00", finished_at=None)
    )
    # No progress files and no step records: activity is `started_at`.
    local.record_workflow_run(_run("run_bare", payload, status="running", started_at="2026-04-16T00:00:00+00:00"))
    # A fresh run with a fresh step record is alive on the same fallback.
    local.record_workflow_run(_run("run_fresh", payload, status="running", started_at=_iso(-30)))
    local.record_workflow_step(_step_record("run_fresh", 0, "cap", status="running", started_at=_iso(-10), finished_at=None))
    client, _app = _client(_dash(root))

    rows = {row["run_id"]: row for row in client.get("/api/runs").json()["runs"]}
    assert rows["run_old"]["is_stale"] is True
    assert rows["run_old"]["last_activity_at"] == "2026-04-15T17:25:15+00:00"
    assert rows["run_old"]["last_activity_source"] == "step_record"
    assert rows["run_bare"]["is_stale"] is True
    assert rows["run_bare"]["last_activity_at"] == "2026-04-16T00:00:00+00:00"
    assert rows["run_bare"]["last_activity_source"] == "started_at"
    assert rows["run_fresh"]["is_stale"] is False
    assert rows["run_fresh"]["display_status"] == "running"

    detail = client.get("/api/runs/run_old").json()
    assert detail["run"]["is_stale"] is True
    assert detail["run"]["last_activity_source"] == "step_record"


def test_running_step_inside_finished_run_is_stale(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    payload = _payload([_step("cap", "capture"), _step("probe", "probe", ["cap"])])
    local.record_workflow_run(
        _run("run_failed", payload, status="failed", finished_at="2026-04-15T00:05:00+00:00", error="boom")
    )
    local.record_workflow_step(_step_record("run_failed", 0, "cap", status="failed"))
    local.record_workflow_step(_step_record("run_failed", 1, "probe", status="running", finished_at=None))
    client, _app = _client(_dash(root))

    detail = client.get("/api/runs/run_failed").json()
    assert detail["run"]["display_status"] == "failed"
    assert detail["run"]["is_stale"] is False, "only a `running` run can be stale"
    assert detail["run"]["last_activity_at"] == "2026-04-15T00:05:00+00:00"
    steps = {step["step_name"]: step for step in detail["steps"]}
    assert (steps["probe"]["status"], steps["probe"]["display_status"]) == ("running", "stale")


def test_liveness_compares_timestamps_not_strings() -> None:
    from pipelines_v2.dashboard.liveness import derive_run_liveness, newest_timestamp

    # `Z` and `+00:00` spellings sort differently as strings.
    assert newest_timestamp(["2026-04-15T10:00:00Z", "2026-04-15T09:59:59.999999+00:00"]) == "2026-04-15T10:00:00Z"
    assert newest_timestamp(["2026-04-15T12:00:00+02:00", "2026-04-15T11:00:00+00:00"]) == "2026-04-15T11:00:00+00:00"
    now = datetime(2026, 4, 15, 10, 1, 0, tzinfo=timezone.utc)
    live = derive_run_liveness(status="running", started_at="2026-04-15T10:00:00Z", now=now)
    assert live.is_stale is False and live.display_status == "running"
    stale = derive_run_liveness(status="running", started_at="2026-04-15T09:00:00Z", now=now)
    assert stale.is_stale is True and stale.display_status == "stale"
    unknown = derive_run_liveness(status="running", started_at="not a time", now=now)
    assert unknown.is_stale is True, "a run with no readable timestamp cannot prove it is alive"


# ---------------------------------------------------------------------------
# 2. Live endpoint
# ---------------------------------------------------------------------------


def test_live_endpoint_joins_records_snapshots_and_events(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    _seed_running_run(root)
    _progress(root, "run_live", step=None, status="running", stage="started", created_at=_iso(-3600), message="workflow started with 3 steps")
    _progress(root, "run_live", step="cap", status="completed", stage="completed", created_at=_iso(-3400), message="step completed")
    _progress(
        root, "run_live", step="probe", status="running", stage="modal_app_started", created_at=_iso(-60),
        runtime_kind="modal", runtime_app_id="ap-test", metrics={"app_name": "xenon-analysis"},
    )
    heartbeat_at = _iso(-5)
    _progress(
        root, "run_live", step="probe", status="running", stage="heartbeat", created_at=heartbeat_at,
        message="step still running",
        metrics={"current": 3, "total": 10, "unit": "examples", "completed_examples": 3, "total_examples": 10},
    )
    client, _app = _client(_dash(root))

    resp = client.get("/api/runs/run_live/live")
    assert resp.status_code == 200
    assert resp.headers["cache-control"] == "no-store"
    live = resp.json()
    assert live["run_id"] == "run_live"
    assert (live["status"], live["display_status"], live["is_stale"]) == ("running", "running", False)
    assert live["last_activity_at"] == heartbeat_at
    assert live["finished_at"] is None and live["error"] is None
    assert live["progress_available"] is True
    assert live["step_counts"] == {
        "total": 3, "completed": 1, "failed": 0, "running": 1, "reused": 0,
        "pending": 1, "blocked": 0, "cancelled": 0, "other": 0,
    }
    assert [step["step_name"] for step in live["steps"]] == ["cap", "probe", "report"], "one entry per declared step"
    probe = live["steps"][1]
    assert (probe["status"], probe["display_status"]) == ("running", "running")
    assert probe["stage"] == "heartbeat"
    assert probe["message"] == "step still running"
    # Metrics pass through, merged across snapshots by the progress store.
    assert probe["metrics"] == {
        "app_name": "xenon-analysis", "current": 3, "total": 10, "unit": "examples",
        "completed_examples": 3, "total_examples": 10,
    }
    assert probe["runtime_app_id"] == "ap-test" and probe["runtime_kind"] == "modal"
    assert probe["last_event_at"] == heartbeat_at
    assert probe["started_at"] is not None and probe["finished_at"] is None
    pending = live["steps"][2]
    assert (pending["status"], pending["stage"], pending["metrics"], pending["last_event_at"]) == ("pending", None, {}, None)

    events = live["events"]
    assert [event["stage"] for event in events] == ["heartbeat", "modal_app_started", "completed", "started"], "newest first"
    assert events[-1]["step_name"] is None, "run events have no step name"
    assert set(events[0]) == {"created_at", "step_name", "status", "stage", "message"}


def test_live_events_order_by_created_at_and_read_only_the_tail(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    _seed_running_run(root)
    base = datetime.now(timezone.utc) - timedelta(seconds=5000)
    events_dir = root / "workflow_progress" / "step_events" / "run_live"
    events_dir.mkdir(parents=True)
    # 3,000 events. `sequence` restarts halfway, as it does when a run is
    # resumed in a new process: ordering must use `created_at`.
    with (events_dir / "probe.jsonl").open("w", encoding="utf-8") as handle:
        for i in range(3000):
            handle.write(json.dumps({
                "run_id": "run_live", "step_name": "probe", "status": "running", "stage": "heartbeat",
                "message": f"beat {i}", "sequence": (i % 1500) + 1,
                "created_at": (base + timedelta(seconds=i)).isoformat(), "metrics": {},
            }) + "\n")
        handle.write('{"run_id": "run_live", "step_name": "probe", "created_at": "trunc')  # partial last line
    client, _app = _client(_dash(root))

    live = client.get("/api/runs/run_live/live?events=5").json()
    assert [event["message"] for event in live["events"]] == [f"beat {i}" for i in (2999, 2998, 2997, 2996, 2995)]
    assert len(client.get("/api/runs/run_live/live").json()["events"]) == 40, "default is 40 events"
    assert len(client.get("/api/runs/run_live/live?events=200").json()["events"]) == 200
    assert client.get("/api/runs/run_live/live?events=0").json()["events"] == []
    assert client.get("/api/runs/run_live/live?events=201").status_code == 422, "max is 200"

    # Only the tail of the file is read.
    from pipelines_v2.dashboard import liveness

    file_size = (events_dir / "probe.jsonl").stat().st_size
    read_sizes: list[int] = []
    real_open = Path.open

    def counting_open(self, *args, **kwargs):
        handle = real_open(self, *args, **kwargs)
        if self.name == "probe.jsonl":
            real_read = handle.read
            handle_read = lambda n=-1: (read_sizes.append(n), real_read(n))[1]  # noqa: E731
            return _ReadProxy(handle, handle_read)
        return handle

    class _ReadProxy:
        def __init__(self, handle, read):
            self._handle, self.read = handle, read

        def __getattr__(self, name):
            return getattr(self._handle, name)

        def __enter__(self):
            self._handle.__enter__()
            return self

        def __exit__(self, *exc):
            return self._handle.__exit__(*exc)

    import unittest.mock

    with unittest.mock.patch.object(Path, "open", counting_open):
        tail = liveness.tail_events(root, "run_live", 5)
    assert len(tail) == 5
    assert read_sizes and max(read_sizes) < file_size / 10


def test_live_endpoint_does_not_reload_the_payload_while_steps_change(tmp_path: Path, monkeypatch) -> None:
    _trust_fresh_files(monkeypatch)
    root = tmp_path / "catalog"
    local = _seed_running_run(root)
    client, app = _client(_dash(root))
    reader = app.state.dashboard_runtime.reader

    assert client.get("/api/runs/run_live/live").status_code == 200
    stripped_loads: list[str] = []
    real_stripped = reader.load_workflow_run_stripped
    monkeypatch.setattr(reader, "load_workflow_run_stripped", lambda *a, **k: (stripped_loads.append("x"), real_stripped(*a, **k))[1])
    monkeypatch.setattr(reader, "load_workflow_run", lambda *a, **k: pytest.fail("the full run record must not be loaded"))
    monkeypatch.setattr(FileCatalog, "load_workflow_run", lambda *a, **k: pytest.fail("the full run record must not be loaded"))

    # A step finishes: only the step directory changes.
    local.record_workflow_step(_step_record("run_live", 1, "probe", status="completed"))
    app.state.dashboard_runtime.live_cache.clear()
    live = client.get("/api/runs/run_live/live").json()
    assert {step["step_name"]: step["status"] for step in live["steps"]}["probe"] == "completed"
    assert stripped_loads == [], "the run file did not change, so it is not read again"


def test_live_endpoint_is_not_cached_past_two_seconds_and_404s(tmp_path: Path) -> None:
    from pipelines_v2.dashboard import server

    assert server._LIVE_TTL <= 2.0
    root = tmp_path / "catalog"
    _seed_running_run(root)
    client, app = _client(_dash(root))
    assert client.get("/api/runs/nope/live").status_code == 404

    assert client.get("/api/runs/run_live/live").json()["steps"][1]["stage"] is None
    _progress(root, "run_live", step="probe", status="running", stage="generation", created_at=_iso(-1))
    # Expire the 1 s burst cache instead of sleeping.
    app.state.dashboard_runtime.live_cache.clear()
    assert client.get("/api/runs/run_live/live").json()["steps"][1]["stage"] == "generation"


def test_live_endpoint_for_finished_run(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    payload = _payload([_step("cap", "capture")])
    local.record_workflow_run(_run("run_done", payload, status="failed", finished_at="2026-04-15T00:05:00+00:00", error="capture failed"))
    local.record_workflow_step(_step_record("run_done", 0, "cap", status="failed"))
    client, _app = _client(_dash(root))
    live = client.get("/api/runs/run_done/live").json()
    assert (live["status"], live["display_status"], live["is_stale"]) == ("failed", "failed", False)
    assert live["error"] == "capture failed"
    assert live["finished_at"] == "2026-04-15T00:05:00+00:00"
    assert live["progress_available"] is False
    assert live["events"] == []


# ---------------------------------------------------------------------------
# 3. Step-count denominators
# ---------------------------------------------------------------------------


def test_step_counts_use_declared_steps_everywhere(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    payload = _payload([_step(f"s{i}", "probe") for i in range(6)])
    local.record_workflow_run(_run("run_counts", payload, status="failed", finished_at="2026-04-15T00:05:00+00:00"))
    for index, status in enumerate(["completed", "reused", "failed", "blocked", "cancelled"]):
        local.record_workflow_step(_step_record("run_counts", index, f"s{index}", status=status))
    client, _app = _client(_dash(root))

    expected = {
        "total": 6, "completed": 1, "failed": 1, "running": 0, "reused": 1,
        "pending": 1, "blocked": 1, "cancelled": 1, "other": 0,
    }
    assert client.get("/api/runs").json()["runs"][0]["step_counts"] == expected
    detail = client.get("/api/runs/run_counts").json()
    assert detail["run"]["step_counts"] == expected
    assert len(detail["steps"]) == expected["total"]
    assert client.get("/api/runs/run_counts/live").json()["step_counts"] == expected


def test_step_count_helpers() -> None:
    from pipelines_v2.dashboard.normalize import build_run_summary, step_counts_from_histogram

    counts = step_counts_from_histogram({"completed": 23, "running": 1}, declared_total=39)
    assert (counts.total, counts.completed, counts.running, counts.pending) == (39, 23, 1, 15)
    counts = step_counts_from_histogram({"completed": 2, "weird": 1}, declared_total=None)
    assert (counts.total, counts.other, counts.pending) == (3, 1, 0)
    counts = step_counts_from_histogram({"cancelled": 1, "canceled": 2}, declared_total=3)
    assert (counts.total, counts.cancelled, counts.other) == (3, 3, 0), "both spellings share one bucket"

    payload = _payload([_step("a", "probe"), _step("b", "probe"), _step("c", "probe")])
    summary = build_run_summary(_run("r", payload), [_step_record("r", 0, "a", status="blocked")])
    assert (summary.step_counts.total, summary.step_counts.blocked, summary.step_counts.pending) == (3, 1, 2)
    assert summary.step_counts.other == 0


# ---------------------------------------------------------------------------
# 4. Payload stripping
# ---------------------------------------------------------------------------


def _dataset_payload(n: int, *, prompt_chars: int = 40) -> dict[str, Any]:
    return {
        "id": f"ds_{n}",
        "name": "tiny",
        "example_count": n,
        "examples": [
            {"key": f"ex{i}", "prompt": f"prompt {i} " + "x" * prompt_chars, "labels": {"class": "pos" if i % 2 == 0 else "neg"}}
            for i in range(n)
        ],
    }


def _seed_run_with_datasets(root: Path, run_id: str = "run_big", *, examples: int = 400, prompt_chars: int = 2000) -> FileCatalog:
    """A run file large enough (> 256 KB) to take the mmap scan route."""
    local = FileCatalog(root=root)
    payload = _payload(
        [
            _step("cap", "capture", dataset=_dataset_payload(examples, prompt_chars=prompt_chars)),
            _step("gen", "generation_run", dataset=_dataset_payload(7)),
            # A dataset nested one level deeper, and a deferred dataset.
            _step("patch", "patched_generation", ["cap"], source={"dataset": _dataset_payload(5), "note": "]\n  ]"}),
            _step("deferred", "capture", dataset={"id": "d", "name": "pg", "source": {"kind": "postgres"}, "fetch": {}, "selection": {}}),
            _step("probe", "probe", ["cap"], examples=[1, 2, 3]),
        ]
    )
    local.record_workflow_run(_run(run_id, payload))
    for index, name in enumerate(["cap", "gen", "patch", "deferred", "probe"]):
        local.record_workflow_step(_step_record(run_id, index, name))
    return local


def test_run_detail_strips_embedded_dataset_examples(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    _seed_run_with_datasets(root)
    file_size = (root / "workflow_runs" / "run_big.json").stat().st_size
    assert file_size > 700_000
    client, app = _client(_dash(root))

    resp = client.get("/api/runs/run_big")
    assert resp.status_code == 200
    assert len(resp.content) < 20_000, "the response no longer carries the datasets"
    detail = resp.json()
    assert detail["payload_stripped"] == {"datasets": 3, "examples": 412}
    steps = {step["name"]: step for step in detail["workflow_payload"]["steps"]}
    assert steps["cap"]["spec"]["dataset"]["examples"] == []
    assert steps["cap"]["spec"]["dataset"]["examples_stripped"] == {"count": 400}
    assert steps["cap"]["spec"]["dataset"]["id"] == "ds_400", "the rest of the dataset is kept"
    assert steps["gen"]["spec"]["dataset"]["examples_stripped"] == {"count": 7}
    assert steps["patch"]["spec"]["source"]["dataset"]["examples_stripped"] == {"count": 5}
    assert steps["patch"]["spec"]["source"]["note"] == "]\n  ]"
    assert "examples_stripped" not in steps["deferred"]["spec"]["dataset"]
    assert steps["probe"]["spec"]["examples"] == [1, 2, 3], "only dataset examples are stripped"

    raw = client.get("/api/runs/run_big/payload").json()
    assert raw["run_id"] == "run_big"
    assert raw["workflow_payload"] == detail["workflow_payload"]
    assert raw["payload_stripped"] == {"datasets": 3, "examples": 412}
    assert client.get("/api/runs/nope/payload").status_code == 404

    # Nothing the server caches holds an example.
    state = app.state.dashboard_runtime
    for cache in (state.run_bundle_cache, state.run_core_cache):
        for _expiry, value in cache._data.values():
            assert "prompt 3 " not in json.dumps(value.run.workflow_payload)
    assert not any(key[0] == "load_workflow_run" for key in getattr(app.state.dashboard_catalog.composite, "_cache", _Empty())._data)

    # The file on disk is untouched.
    assert (root / "workflow_runs" / "run_big.json").stat().st_size == file_size


class _Empty:
    _data: dict[Any, Any] = {}


def test_scan_route_and_in_memory_route_strip_identically(tmp_path: Path) -> None:
    from pipelines_v2.dashboard import payload as payload_module
    from pipelines_v2.dashboard.payload import read_run_file_stripped, strip_payload_examples

    root = tmp_path / "catalog"
    _seed_run_with_datasets(root)
    path = root / "workflow_runs" / "run_big.json"
    full = json.loads(path.read_text())

    scanned_calls: list[int] = []
    real_scan = payload_module._scan_without_examples

    def spy(view, keep):
        result = real_scan(view, keep)
        scanned_calls.append(0 if result is None else result[1].datasets)
        return result

    payload_module._scan_without_examples = spy
    try:
        scanned, scan_stats = read_run_file_stripped(path)
    finally:
        payload_module._scan_without_examples = real_scan
    assert scanned_calls == [3], "the mmap scan handled every dataset"

    reference, memory_stats = strip_payload_examples(full["workflow_payload"])
    assert scanned["workflow_payload"] == reference
    assert scan_stats.to_dict() == memory_stats.to_dict() == {"datasets": 3, "examples": 412}
    assert {k: v for k, v in scanned.items() if k != "workflow_payload"} == {
        k: v for k, v in full.items() if k != "workflow_payload"
    }
    # The input of the in-memory route is not modified.
    assert len(full["workflow_payload"]["steps"][0]["spec"]["dataset"]["examples"]) == 400

    # A single-line file has no layout to scan. It is parsed and stripped.
    compact = tmp_path / "compact.json"
    compact.write_text(json.dumps(full))
    compact_record, compact_stats = read_run_file_stripped(compact)
    assert compact_record["workflow_payload"] == reference
    assert compact_stats.to_dict() == {"datasets": 3, "examples": 412}

    # `keep_steps` keeps the examples of the named step only.
    kept, kept_stats = read_run_file_stripped(path, keep_steps={"cap"})
    kept_steps = {step["name"]: step for step in kept["workflow_payload"]["steps"]}
    assert len(kept_steps["cap"]["spec"]["dataset"]["examples"]) == 400
    assert "examples_stripped" not in kept_steps["cap"]["spec"]["dataset"]
    assert kept_steps["gen"]["spec"]["dataset"]["examples"] == []
    assert kept_stats.to_dict() == {"datasets": 2, "examples": 12}


def test_strip_marks_datasets_whose_examples_were_removed_upstream() -> None:
    from pipelines_v2.dashboard.payload import strip_payload_examples

    # Shape produced by the Postgres light query: the `examples` key is gone.
    payload = _payload([
        _step("old", "capture", dataset={"id": "a", "name": "n"}),
        _step("new", "capture", dataset={"id": "b", "name": "n", "example_count": 12}),
        _step("empty", "capture", dataset={"id": "c", "name": "n", "example_count": 0, "examples": []}),
    ])
    stripped, stats = strip_payload_examples(payload)
    steps = {step["name"]: step["spec"]["dataset"] for step in stripped["steps"]}
    assert steps["old"]["examples_stripped"] == {"count": None}
    assert steps["new"]["examples_stripped"] == {"count": 12}
    assert "examples_stripped" not in steps["empty"]
    assert stats.to_dict() == {"datasets": 2, "examples": None}


def test_previews_still_read_examples_of_a_stripped_run(tmp_path: Path) -> None:
    """The previews need the examples the run detail strips."""
    from pipelines_v2.api import CaptureSpec, Dataset, Example, GenerationSpec
    from pipelines_v2.engine.toy import ToyEngine
    from pipelines_v2.operations.capture.sites import ResidualSite
    from pipelines_v2.workflow.specs import WorkflowSpec, WorkflowStep

    examples = [
        Example(key=f"ex{i}", prompt=f"Prompt number {i} " + "y" * 3000, labels={"class": "pos" if i % 4 else "neg"})
        for i in range(200)
    ]
    workflow = WorkflowSpec(
        name="real",
        steps=(
            WorkflowStep(
                name="cap",
                runner="capture",
                spec=CaptureSpec(
                    engine=ToyEngine(),
                    dataset=Dataset.from_examples(examples, name="tiny"),
                    sites=(ResidualSite(name="resid", site="post", layers=(0,)),),
                    generation=GenerationSpec(max_tokens=4),
                    prompt_metadata_builder=None,
                ),
            ),
        ),
    )
    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    local.record_workflow_run(_run("run_real", workflow.to_dict()))
    local.record_workflow_step(_step_record("run_real", 0, "cap"))
    assert (root / "workflow_runs" / "run_real.json").stat().st_size > 600_000
    client, _app = _client(_dash(root))

    detail = client.get("/api/runs/run_real").json()
    assert detail["payload_stripped"] == {"datasets": 1, "examples": 200}
    assert detail["workflow_payload"]["steps"][0]["spec"]["dataset"]["examples"] == []

    preview = client.get("/api/runs/run_real/steps/cap/dataset-preview?sample_size=3").json()
    assert preview["available"] is True
    assert preview["total_rows"] == 200
    assert [row["example_key"] for row in preview["rows"]] == ["ex0", "ex1", "ex2"]

    prompt = client.get("/api/runs/run_real/steps/cap/prompt-preview?max_examples=2").json()
    assert prompt["available"] is True
    assert prompt["examples"][0]["text"].startswith("Prompt number 0")

    labels = client.get("/api/runs/run_real/steps/cap/label-preview?sample_size=4").json()
    assert labels["available"] is True
    assert labels["total_rows"] == 200


def test_edges_survive_a_spec_that_rejects_a_stripped_dataset() -> None:
    """A step that cannot be rehydrated keeps the edges found in its payload."""
    from pipelines_v2.dashboard.normalize import build_run_detail

    payload = _payload([
        _step("dictionary", "definitely_not_registered"),
        # Unknown kind with a StepRef-shaped input and no declared dependency.
        _step("splice", "definitely_not_registered", dictionary={"step": "dictionary", "output": "artifact"}),
        _step("score", "definitely_not_registered", ["splice"], feature={"step": "dictionary", "feature_name": "f"}),
    ])
    detail = build_run_detail(_run("r", payload), [])
    edges = sorted((edge.source, edge.target, edge.kind) for edge in detail.edges)
    assert edges == [
        ("dictionary", "score", "resolved"),
        ("dictionary", "splice", "resolved"),
        ("splice", "score", "declared"),
    ]


# ---------------------------------------------------------------------------
# 5. Artifact manifest index
# ---------------------------------------------------------------------------


def test_artifact_index_resolves_newest_manifest_per_step_and_tracks_changes(tmp_path: Path, monkeypatch) -> None:
    _trust_fresh_files(monkeypatch)
    from pipelines_v2.dashboard.caching import ArtifactIndex

    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    local.record_artifact(_manifest("a_old", run_id="r1", step_name="probe", created_at="2026-04-15T00:00:00+00:00"))
    local.record_artifact(_manifest("a_new", run_id="r1", step_name="probe", created_at="2026-04-16T00:00:00+00:00"))
    local.record_artifact(_manifest("a_other", run_id="r2", step_name="probe"))
    local.record_artifact(_manifest("a_no_context"))
    # A manifest above the small-file threshold is indexed from its head and tail.
    local.record_artifact(
        _manifest("a_big", run_id="r1", step_name="cap", example_coverage={"example_keys": [f"key_{i:06d}" for i in range(4000)]})
    )
    assert (root / "a_big.json").stat().st_size > 16_384
    (root / "workflow_runs").mkdir()
    (root / "workflow_runs" / "r1.json").write_text("{}")

    index = ArtifactIndex(root)
    found = index.find_for_step(run_id="r1", workflow_step_key="wh_r1.probe")
    assert found is not None and found.artifact_id == "a_new"
    assert index.find_for_step(run_id="r1", workflow_step_key="wh_r1.cap").artifact_id == "a_big"
    assert index.find_for_step(run_id="r1", workflow_step_key="wh_r1.missing") is None
    assert index.artifact_ids_for_run("r2") == {"wh_r2.probe": "a_other"}
    assert index.load("a_no_context").artifact_id == "a_no_context"
    assert index.load("nope") is None and index.load("../workflow_runs/r1") is None
    stats = index.stats()
    assert (stats["scans"], stats["files_parsed"], stats["manifests_indexed"]) == (1, 5, 5)

    # Repeat lookups do not rescan.
    for _ in range(20):
        index.find_for_step(run_id="r1", workflow_step_key="wh_r1.probe")
    assert index.stats()["scans"] == 1

    # A new manifest changes the directory mtime: one rescan that parses one file.
    time.sleep(0.01)
    local.record_artifact(_manifest("a_newest", run_id="r1", step_name="probe", created_at="2026-04-17T00:00:00+00:00"))
    assert index.find_for_step(run_id="r1", workflow_step_key="wh_r1.probe").artifact_id == "a_newest"
    stats = index.stats()
    assert (stats["scans"], stats["files_parsed"], stats["manifests_indexed"]) == (2, 6, 6)

    # The answers match the file catalog's full scan.
    for run_id, step in (("r1", "probe"), ("r1", "cap"), ("r2", "probe"), ("r3", "probe")):
        expected = local.find_artifact_for_workflow_step(run_id=run_id, workflow_step_key=f"wh_{run_id}.{step}")
        actual = index.find_for_step(run_id=run_id, workflow_step_key=f"wh_{run_id}.{step}")
        assert (actual.artifact_id if actual else None) == (expected.artifact_id if expected else None)


def test_artifact_index_builds_once_for_concurrent_lookups(tmp_path: Path, monkeypatch) -> None:
    _trust_fresh_files(monkeypatch)
    from pipelines_v2.dashboard.caching import ArtifactIndex

    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    for i in range(60):
        local.record_artifact(_manifest(f"a{i}", run_id="r1", step_name=f"s{i}"))
    index = ArtifactIndex(root)
    barrier = threading.Barrier(8)
    results: list[str | None] = []
    errors: list[BaseException] = []

    def worker(i: int) -> None:
        try:
            barrier.wait()
            manifest = index.find_for_step(run_id="r1", workflow_step_key=f"wh_r1.s{i}")
            results.append(manifest.artifact_id if manifest else None)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors
    assert sorted(results) == sorted(f"a{i}" for i in range(8))
    assert index.stats()["files_parsed"] == 60, "every manifest is parsed exactly once"


def test_step_endpoints_resolve_manifests_without_scanning_per_step(tmp_path: Path, monkeypatch) -> None:
    _trust_fresh_files(monkeypatch)
    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    names = [f"s{i}" for i in range(12)]
    payload = _payload([_step(name, "probe") for name in names])
    local.record_workflow_run(_run("run_m", payload))
    for index, name in enumerate(names[:10]):
        local.record_artifact(_manifest(f"art_{name}", run_id="run_m", step_name=name))
        local.record_workflow_step(_step_record("run_m", index, name, artifact_id=f"art_{name}", artifact_kind="probe"))
    # A failed step whose record names no artifact, but a manifest exists.
    local.record_artifact(_manifest("art_orphan", run_id="run_m", step_name="s10"))
    local.record_workflow_step(_step_record("run_m", 10, "s10", status="failed"))
    for i in range(40):
        local.record_artifact(_manifest(f"unrelated_{i}", run_id="other", step_name=f"x{i}"))

    monkeypatch.setattr(
        FileCatalog,
        "find_artifact_for_workflow_step",
        lambda *a, **k: pytest.fail("the per-step full manifest scan must not run"),
    )
    client, app = _client(_dash(root))
    index = app.state.dashboard_runtime.reader.artifacts

    details = client.get("/api/runs/run_m/steps-detail").json()["step_details"]
    by_name = {detail["step"]["step_name"]: detail for detail in details}
    assert by_name["s3"]["artifact"]["artifact_id"] == "art_s3"
    assert by_name["s10"]["artifact"]["artifact_id"] == "art_orphan", "found through the index"
    assert by_name["s11"]["artifact"] is None
    assert index.stats()["scans"] == 1

    # The bundle keeps the resolved manifests: more step requests add no scans.
    for name in names:
        assert client.get(f"/api/runs/run_m/steps/{name}").status_code == 200
        assert client.get(f"/api/runs/run_m/steps/{name}/result").status_code == 200
    assert index.stats()["scans"] == 1

    # A run whose records all name their artifact needs no scan at all.
    local.record_workflow_run(_run("run_direct", _payload([_step("s0", "probe")])))
    local.record_artifact(_manifest("art_direct", run_id="run_direct", step_name="s0"))
    local.record_workflow_step(_step_record("run_direct", 0, "s0", artifact_id="art_direct", artifact_kind="probe"))
    client2, app2 = _client(_dash(root))
    assert client2.get("/api/runs/run_direct/steps/s0").json()["artifact"]["artifact_id"] == "art_direct"
    assert app2.state.dashboard_runtime.reader.artifacts.stats()["scans"] == 0


# ---------------------------------------------------------------------------
# 6. Run list
# ---------------------------------------------------------------------------


def test_run_list_reads_summaries_only_and_reports_total(tmp_path: Path, monkeypatch) -> None:
    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    payload = _payload([_step("cap", "capture"), _step("report", "report", ["cap"])], name="wf_a")
    for i in range(5):
        local.record_workflow_run(
            _run(f"run_{i}", payload if i < 4 else _payload([_step("cap", "capture")], name="wf_b"),
                 status="completed" if i % 2 == 0 else "failed", started_at=f"2026-04-1{i}T00:00:00+00:00",
                 finished_at=f"2026-04-1{i}T01:00:00+00:00")
        )
        local.record_workflow_step(_step_record(f"run_{i}", 0, "cap"))
    # The run files are unreadable: the list must not need them.
    for path in (root / "workflow_runs").glob("*.json"):
        path.write_text("{not valid json")
    for method in ("list_workflow_runs", "load_workflow_run", "list_workflow_runs_light"):
        monkeypatch.setattr(FileCatalog, method, lambda *a, **k: pytest.fail("the list must not go through FileCatalog"))
    before = _tree(root)
    client, app = _client(_dash(root))

    body = client.get("/api/runs?limit=2").json()
    assert [row["run_id"] for row in body["runs"]] == ["run_4", "run_3"], "newest first"
    assert body["total"] == 5, "count before limit"
    assert body["warnings"] == []
    row = body["runs"][1]
    assert row["step_counts"]["total"] == 2 and row["step_counts"]["pending"] == 1
    assert row["has_report"] is True and row["report_local"] is False
    assert body["runs"][0]["has_report"] is False and body["runs"][0]["report_local"] is None

    assert client.get("/api/runs?status=failed").json()["total"] == 2
    filtered = client.get("/api/runs?workflow_name=wf_a&limit=1").json()
    assert (len(filtered["runs"]), filtered["total"]) == (1, 4)
    assert _tree(root) == before, "listing writes nothing"

    # No cache holds a full run record.
    state = app.state.dashboard_runtime
    assert state.run_bundle_cache.live_entries() == 0 and state.run_core_cache.live_entries() == 0


def test_run_list_summarizes_a_run_without_sidecar_in_memory(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    payload = _payload([_step("cap", "capture"), _step("report", "report", ["cap"])])
    local.record_workflow_run(_run("run_legacy", payload))
    local.record_workflow_step(_step_record("run_legacy", 0, "cap"))
    (root / "workflow_run_summaries" / "run_legacy.json").unlink()
    before = _tree(root)
    client, _app = _client(_dash(root))

    row = client.get("/api/runs").json()["runs"][0]
    assert row["run_id"] == "run_legacy"
    assert row["step_counts"]["total"] == 2 and row["step_counts"]["completed"] == 1
    assert row["has_report"] is True
    assert _tree(root) == before, "the sidecar is not backfilled by a read"


class _FakePg:
    """Stand-in for DashboardPg. `fail` makes every query raise."""

    def __init__(self, rows: list[dict[str, Any]] | None = None, *, fail: bool = False) -> None:
        self.rows = rows or []
        self.fail = fail
        self.light_calls = 0
        self.header_calls = 0
        self.light_run_calls = 0
        self.runs: dict[str, WorkflowRunRecord] = {}
        self.steps: dict[str, list[WorkflowStepRecord]] = {}

    def _check(self) -> None:
        if self.fail:
            raise ConnectionError("could not connect to server: Connection refused")

    def list_workflow_runs_light(self, *, workflow_name=None, status=None, limit=None, **_kw):
        self.light_calls += 1
        self._check()
        rows = [r for r in self.rows if (status is None or r["status"] == status)]
        return rows[:limit] if limit is not None else rows

    def list_workflow_run_ids(self, *, workflow_name=None, status=None, **_kw):
        self._check()
        return [r["run_id"] for r in self.rows if (status is None or r["status"] == status)]

    def step_status_counts(self, run_ids):
        self._check()
        return {rid: {"completed": 1} for rid in run_ids}

    def step_last_activity(self, run_ids):
        self._check()
        return {rid: "2026-04-15T00:00:10+00:00" for rid in run_ids}

    def report_artifact_ids_for_runs(self, run_ids):
        self._check()
        return {}

    def batch_load_artifacts(self, ids):
        self._check()
        return {}

    def find_artifacts_for_run(self, run_id):
        self._check()
        return {}

    def load_workflow_run_light(self, run_id):
        self.light_run_calls += 1
        self._check()
        return self.runs.get(run_id)

    def load_workflow_run_header(self, run_id):
        self.header_calls += 1
        self._check()
        run = self.runs.get(run_id)
        if run is None:
            return None
        return {
            "run_id": run.run_id, "workflow_name": run.workflow_name, "workflow_hash": run.workflow_hash,
            "workflow_spec_hash": run.workflow_spec_hash, "status": run.status, "started_at": run.started_at,
            "parent_run_id": run.parent_run_id, "finished_at": run.finished_at, "error": run.error,
        }

    def load_workflow_run(self, run_id):
        self._check()
        return self.runs.get(run_id)

    def list_workflow_steps(self, run_id):
        self._check()
        return list(self.steps.get(run_id, []))

    def load_artifact(self, artifact_id):
        self._check()
        return None

    def find_artifact_for_workflow_step(self, **_kw):
        self._check()
        return None

    def stats(self):
        return {"pool": {}}

    def close(self):
        pass


def _pg_row(run_id: str, *, status: str = "completed", started_at: str = "2026-05-01T00:00:00+00:00", step_total: int | None = 4) -> dict[str, Any]:
    row = {
        "run_id": run_id, "workflow_name": "remote", "workflow_hash": "wh_" + run_id, "workflow_spec_hash": "wsh",
        "status": status, "started_at": started_at, "parent_run_id": None,
        "finished_at": None if status == "running" else "2026-05-01T01:00:00+00:00", "error": None, "has_report": False,
    }
    if step_total is not None:
        row["step_total"] = step_total
    return row


def test_run_list_merges_postgres_rows_with_local_rows(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    local.record_workflow_run(_run("run_local", _payload([_step("cap", "capture")]), started_at="2026-04-15T00:00:00+00:00", finished_at="2026-04-15T01:00:00+00:00"))
    pg = _FakePg([_pg_row("run_pg_a"), _pg_row("run_pg_b", status="running", started_at="2026-04-20T00:00:00+00:00")])
    client, _app = _client(_dash(root, pg=pg))

    body = client.get("/api/runs").json()
    assert [row["run_id"] for row in body["runs"]] == ["run_pg_a", "run_pg_b", "run_local"]
    assert body["total"] == 3 and body["warnings"] == []
    rows = {row["run_id"]: row for row in body["runs"]}
    # Declared total comes from the row; recorded steps from the histogram.
    assert rows["run_pg_a"]["step_counts"]["total"] == 4 and rows["run_pg_a"]["step_counts"]["pending"] == 3
    # A Postgres-only `running` run has no progress files: step records decide.
    assert rows["run_pg_b"]["is_stale"] is True
    assert rows["run_pg_b"]["last_activity_at"] == "2026-04-15T00:00:10+00:00"
    assert rows["run_pg_b"]["last_activity_source"] == "step_record"
    assert client.get("/api/runs?limit=1").json()["total"] == 3


def test_run_list_serves_local_rows_with_a_warning_when_postgres_fails(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    local.record_workflow_run(_run("run_local", _payload([_step("cap", "capture")])))
    pg = _FakePg([_pg_row("run_pg_a")], fail=True)
    client, app = _client(_dash(root, pg=pg))

    resp = client.get("/api/runs")
    assert resp.status_code == 200
    body = resp.json()
    assert [row["run_id"] for row in body["runs"]] == ["run_local"]
    assert body["total"] == 1
    assert len(body["warnings"]) == 1
    assert "Postgres catalog is unreachable" in body["warnings"][0]
    assert "showing local runs only" in body["warnings"][0]

    # The failure is remembered: the next poll does not wait for Postgres again.
    app.state.dashboard_runtime.runs_cache.clear()
    assert client.get("/api/runs").json()["warnings"] == body["warnings"]
    assert pg.light_calls == 1

    # Local run pages keep working while Postgres is down.
    assert client.get("/api/runs/run_local").status_code == 200
    assert client.get("/api/runs/run_local/live").status_code == 200
    assert client.get("/api/runs/run_pg_a").status_code == 404


def test_postgres_guard_fails_fast_after_a_connection_error() -> None:
    from pipelines_v2.dashboard.server import PostgresUnavailable, _PgGuard

    class Pg:
        def __init__(self) -> None:
            self.calls = 0
            self.error: Exception | None = None

        def list_workflow_steps(self, run_id: str):
            self.calls += 1
            if self.error is not None:
                raise self.error
            return [run_id]

        def stats(self):
            return {"pool": {}}

    pg = Pg()
    guard = _PgGuard(pg, cooldown_seconds=0.2)
    assert guard.list_workflow_steps("r") == ["r"]
    assert getattr(guard, "not_a_method", None) is None, "missing methods stay missing"

    # A query error is not an outage: the next call still reaches Postgres.
    pg.error = ValueError("bad sql")
    with pytest.raises(ValueError):
        guard.list_workflow_steps("r")
    assert guard.available is True

    # A connection error marks Postgres down: calls fail at once, without a query.
    pg.error = ConnectionError("connection refused")
    with pytest.raises(ConnectionError):
        guard.list_workflow_steps("r")
    calls = pg.calls
    assert guard.available is False
    for _ in range(5):
        with pytest.raises(PostgresUnavailable, match="connection refused"):
            guard.list_workflow_steps("r")
    assert pg.calls == calls
    assert guard.stats() == {"pool": {}}, "introspection is not guarded"

    # After the cooldown the next call tries again.
    pg.error = None
    time.sleep(0.25)
    assert guard.list_workflow_steps("r") == ["r"]


def test_postgres_only_run_refreshes_status_without_reloading_the_payload(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    FileCatalog(root=root)
    pg = _FakePg([_pg_row("run_pg", status="running")])
    payload = _payload([_step("cap", "capture", dataset={"id": "d", "name": "n", "example_count": 9})])
    pg.runs["run_pg"] = _run("run_pg", payload, status="running", started_at=_iso(-30))
    pg.steps["run_pg"] = [_step_record("run_pg", 0, "cap", status="running", started_at=_iso(-20), finished_at=None)]
    client, app = _client(_dash(root, pg=pg))
    state = app.state.dashboard_runtime

    detail = client.get("/api/runs/run_pg").json()
    assert detail["run"]["status"] == "running" and detail["run"]["is_stale"] is False
    assert detail["payload_stripped"] == {"datasets": 1, "examples": 9}
    assert pg.light_run_calls == 1

    # The run finishes in Postgres. Once the short bundle TTL passes, the
    # status is refreshed from the header; the payload is not fetched again.
    pg.runs["run_pg"] = _run("run_pg", payload, status="completed", started_at=pg.runs["run_pg"].started_at, finished_at=_iso(0))
    pg.steps["run_pg"] = [_step_record("run_pg", 0, "cap", status="completed")]
    state.run_bundle_cache.clear()
    detail = client.get("/api/runs/run_pg").json()
    assert detail["run"]["status"] == "completed"
    assert detail["steps"][0]["status"] == "completed"
    assert pg.light_run_calls == 1 and pg.header_calls >= 1


# ---------------------------------------------------------------------------
# 7. Cache validity
# ---------------------------------------------------------------------------


def test_resumed_run_shows_its_new_state_on_the_next_request(tmp_path: Path, monkeypatch) -> None:
    _trust_fresh_files(monkeypatch)
    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    payload = _payload([_step("cap", "capture"), _step("probe", "probe", ["cap"])])
    local.record_workflow_run(_run("run_r", payload, status="failed", finished_at="2026-04-15T00:05:00+00:00", error="boom"))
    local.record_workflow_step(_step_record("run_r", 0, "cap", status="failed"))
    client, app = _client(_dash(root))
    state = app.state.dashboard_runtime

    def snapshot() -> tuple[Any, ...]:
        detail = client.get("/api/runs/run_r").json()
        steps = client.get("/api/runs/run_r/steps-detail").json()["step_details"]
        live = client.get("/api/runs/run_r/live").json()
        row = client.get("/api/runs").json()["runs"][0]
        return (
            detail["run"]["status"],
            {step["step_name"]: step["status"] for step in detail["steps"]},
            {d["step"]["step_name"]: d["step"]["status"] for d in steps},
            live["status"],
            row["status"],
            row["step_counts"]["completed"],
        )

    assert snapshot() == ("failed", {"cap": "failed", "probe": "pending"}, {"cap": "failed", "probe": "pending"}, "failed", "failed", 0)
    assert state.run_bundle_cache.live_entries() == 1, "the terminal bundle is cached"

    # Resume: the run goes back to `running`, the failed step completes.
    time.sleep(0.01)
    local.record_workflow_run(_run("run_r", payload, status="running", started_at=_iso(-5)))
    local.record_workflow_step(_step_record("run_r", 0, "cap", status="completed", started_at=_iso(-4), finished_at=_iso(-3)))
    local.record_workflow_step(_step_record("run_r", 1, "probe", status="running", started_at=_iso(-2), finished_at=None))
    state.runs_cache.clear()   # 2 s burst caches; cleared instead of sleeping
    state.live_cache.clear()
    assert snapshot() == ("running", {"cap": "completed", "probe": "running"}, {"cap": "completed", "probe": "running"}, "running", "running", 1)

    # A change to the step directory alone is seen too.
    time.sleep(0.01)
    local.record_workflow_step(_step_record("run_r", 1, "probe", status="completed"))
    assert client.get("/api/runs/run_r").json()["run"]["step_counts"]["completed"] == 2


def test_cache_ttls_no_longer_depend_on_run_status(tmp_path: Path) -> None:
    from pipelines_v2.dashboard import server
    from pipelines_v2.dashboard.caching import STEP_LIST_TTL_CAP_SECONDS, CachedCatalog

    assert STEP_LIST_TTL_CAP_SECONDS <= 5.0
    assert server._REMOTE_ACTIVE_TTL <= 5.0 and server._REMOTE_TERMINAL_TTL <= 60.0

    local = FileCatalog(root=tmp_path / "catalog")
    payload = _payload([_step("cap", "capture")])
    local.record_workflow_run(_run("r", payload, status="completed"))
    local.record_workflow_step(_step_record("r", 0, "cap"))
    cached = CachedCatalog(local, local=local, hot_ttl=15.0, cold_ttl=3600.0)
    cached.load_workflow_run("r")
    cached.list_workflow_steps("r")
    expiry, _value = cached._cache._data[("list_workflow_steps", "r")]
    assert expiry - time.monotonic() <= STEP_LIST_TTL_CAP_SECONDS + 0.1, "not the 3600 s terminal TTL"


# ---------------------------------------------------------------------------
# 8. Families
# ---------------------------------------------------------------------------


def test_every_registered_operation_kind_has_a_family() -> None:
    from pipelines_v2.dashboard.normalize import FAMILIES, family_for_kind
    from pipelines_v2.operations.registry import _OPERATION_REGISTRATIONS

    families = {kind: family_for_kind(kind) for kind in _OPERATION_REGISTRATIONS}
    assert all(family in FAMILIES for family in families.values())
    unmapped = sorted(kind for kind, family in families.items() if family == "other")
    assert unmapped == [], f"registered kinds without a family: {unmapped}"

    expected = {
        "capture": "capture",
        "generation_run": "generation",
        "patched_generation": "intervention",
        "patch_comparison": "intervention",
        "persisted_probe_import": "readout",
        "persisted_probe_inference": "readout",
        "assistant_axis_trait_coordinate": "mechinterp",
        "refusal_direction": "mechinterp",
        "truthfulness_score": "mechinterp",
        "sae_feature_splice": "representation",
        "external_mattr": "attribution",
        "diffusion_generate": "generation",
        "diffusion_capture": "capture",
        "diffusion_intervene": "intervention",
        "transform": "derive",
        "report": "report",
    }
    assert {kind: families[kind] for kind in expected} == expected


def test_family_falls_back_to_other_and_is_never_null(tmp_path: Path) -> None:
    from pipelines_v2.dashboard.normalize import family_for_kind
    from pipelines_v2.operations import registry

    assert family_for_kind(None) == "other"
    assert family_for_kind("") == "other"
    assert family_for_kind("never_heard_of_it") == "other"
    assert family_for_kind("emotion_future_op") == "mechinterp", "prefix rule for lazy mechinterp kinds"

    # A kind registered after import is derived from the registry.
    kind = "test_registered_generation_kind"
    registry._OPERATION_REGISTRATIONS[kind] = registry.OperationRegistration(
        loader=lambda payload: None, placement="generation", artifact_kind=kind
    )
    try:
        assert family_for_kind(kind) == "generation"
    finally:
        registry._OPERATION_REGISTRATIONS.pop(kind, None)

    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    local.record_workflow_run(_run("r", _payload([_step("a", "never_heard_of_it"), {"name": "b", "runner": "r", "spec": {}}])))
    client, _app = _client(_dash(root))
    detail = client.get("/api/runs/r").json()
    assert [step["family"] for step in detail["steps"]] == ["other", "other"]
    assert [node["family"] for node in detail["nodes"]] == ["other", "other"]
    assert [step["family"] for step in client.get("/api/runs/r/live").json()["steps"]] == ["other", "other"]


# ---------------------------------------------------------------------------
# 9. Availability flags
# ---------------------------------------------------------------------------


def test_result_flags_mean_the_dashboard_can_show_the_result_now(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    names = ["local", "remote", "deleted", "noresult", "noartifact", "copied"]
    payload = _payload([_step(name, "probe") for name in names] + [_step("report", "report", names)])
    local.record_workflow_run(_run("run_f", payload))

    result_file = tmp_path / "artifacts" / "local" / "result.json"
    result_file.parent.mkdir(parents=True)
    result_file.write_text(json.dumps({"summary": {"accuracy": 0.9}}))
    report_root = tmp_path / "reports" / "report_f"
    (report_root / "results").mkdir(parents=True)
    (report_root / "report.json").write_text(json.dumps({"template": "summary"}))
    (report_root / "results" / "copied_results.json").write_text(json.dumps({"summary": {"auc": 0.7}}))

    refs = {
        "local": {"result": {"store": "local", "path": str(result_file), "format": "json"}},
        "remote": {"result": {"store": "modal_volume", "name": "xenon-data", "path": "/data/artifacts/x/result.json"}},
        "deleted": {"result": {"store": "local", "path": str(tmp_path / "gone" / "result.json"), "format": "json"}},
        "noresult": {"manifest": {"store": "local", "path": "x"}},
        "copied": {"result": {"store": "modal_volume", "name": "xenon-data", "path": "/data/artifacts/y/result.json"}},
    }
    for index, name in enumerate(names):
        if name == "noartifact":
            local.record_workflow_step(_step_record("run_f", index, name, status="failed"))
            continue
        local.record_artifact(_manifest(f"art_{name}", run_id="run_f", step_name=name, storage_refs=refs[name]))
        local.record_workflow_step(_step_record("run_f", index, name, artifact_id=f"art_{name}", artifact_kind="probe"))
    local.record_artifact(
        _manifest(
            "art_report", kind="report", run_id="run_f", step_name="report",
            metadata={"published_report": {"output_dir": str(report_root), "results_dir": str(report_root / "results")}},
        )
    )
    local.record_workflow_step(_step_record("run_f", 6, "report", artifact_id="art_report", artifact_kind="report"))
    client, _app = _client(_dash(root))

    details = {d["step"]["step_name"]: d for d in client.get("/api/runs/run_f/steps-detail").json()["step_details"]}
    expected = {
        "local": ("local", True),
        "remote": ("remote", False),
        "deleted": ("missing", False),
        "noresult": ("none", False),
        "noartifact": ("none", False),
        "copied": ("local", True),   # a local report holds a copy
    }
    for name, (location, has_results) in expected.items():
        detail = details[name]
        assert (detail["result_location"], detail["has_results"]) == (location, has_results), name
        result = client.get(f"/api/runs/run_f/steps/{name}/result").json()
        assert result["available"] is has_results, f"{name}: the flag must match the result endpoint"
        if detail["result_summary"] is not None:
            assert detail["result_summary"]["raw_available"] is has_results
        single = client.get(f"/api/runs/run_f/steps/{name}").json()
        assert (single["result_location"], single["has_results"]) == (location, has_results)
    assert "no longer exists" in client.get("/api/runs/run_f/steps/deleted/result").json()["reason"]
    assert details["remote"]["has_artifact"] is True


def test_report_availability_requires_report_json_and_resolves_relative_dirs(tmp_path: Path, monkeypatch) -> None:
    from pipelines_v2.dashboard import reports
    from pipelines_v2.dashboard.reports import ReportUnavailable, report_is_local, resolve_report_root

    workspace = tmp_path / "workspace"
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    monkeypatch.setattr(reports, "_workspace_root", lambda: workspace)

    def report(artifact_id: str, output_dir: str | None) -> ArtifactManifest:
        metadata = {"published_report": {"output_dir": output_dir}} if output_dir is not None else {}
        return _manifest(artifact_id, kind="report", metadata=metadata)

    # Relative dir, present under the workspace root (not under the cwd).
    good = workspace / "reports" / "good"
    good.mkdir(parents=True)
    (good / "report.json").write_text("{}")
    assert resolve_report_root(report("r_good", "reports/good")) == good.resolve()
    assert report_is_local(report("r_good", "reports/good")) is True

    # An empty shell: the directory exists, the report does not.
    (workspace / "reports" / "shell" / "tables").mkdir(parents=True)
    with pytest.raises(ReportUnavailable, match="has no report.json"):
        resolve_report_root(report("r_shell", "reports/shell"))
    assert report_is_local(report("r_shell", "reports/shell")) is False

    with pytest.raises(ReportUnavailable, match="does not exist"):
        resolve_report_root(report("r_gone", "reports/gone"))
    assert report_is_local(report("r_none", None)) is False
    assert report_is_local(None) is False

    # The working directory is the second candidate.
    cwd_report = elsewhere / "local_reports" / "r"
    cwd_report.mkdir(parents=True)
    (cwd_report / "report.json").write_text("{}")
    assert resolve_report_root(report("r_cwd", "local_reports/r")) == cwd_report.resolve()

    # An absolute path is used as recorded.
    assert resolve_report_root(report("r_abs", str(good))) == good.resolve()


def test_report_flags_on_list_rows_and_run_detail(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    payload = _payload([_step("cap", "capture"), _step("report", "report", ["cap"])])

    def seed(run_id: str, report_dir: Path | None, started_at: str) -> None:
        local.record_workflow_run(_run(run_id, payload, started_at=started_at))
        local.record_workflow_step(_step_record(run_id, 0, "cap"))
        if report_dir is None:
            local.record_workflow_step(_step_record(run_id, 1, "report", status="failed"))
            return
        local.record_artifact(
            _manifest(f"rep_{run_id}", kind="report", run_id=run_id, step_name="report",
                      metadata={"published_report": {"output_dir": str(report_dir)}})
        )
        local.record_workflow_step(_step_record(run_id, 1, "report", artifact_id=f"rep_{run_id}", artifact_kind="report"))

    ready = tmp_path / "reports" / "ready"
    ready.mkdir(parents=True)
    (ready / "report.json").write_text(json.dumps({"template": "summary"}))
    shell = tmp_path / "reports" / "shell"
    shell.mkdir(parents=True)
    seed("run_ready", ready, "2026-04-15T03:00:00+00:00")
    seed("run_shell", shell, "2026-04-15T02:00:00+00:00")
    seed("run_noreport", None, "2026-04-15T01:00:00+00:00")
    local.record_workflow_run(_run("run_plain", _payload([_step("cap", "capture")]), started_at="2026-04-15T00:00:00+00:00"))
    client, _app = _client(_dash(root))

    rows = {row["run_id"]: row for row in client.get("/api/runs").json()["runs"]}
    assert rows["run_ready"]["report_local"] is True
    assert rows["run_shell"]["report_local"] is False
    assert rows["run_noreport"]["report_local"] is False
    assert rows["run_plain"]["report_local"] is None and rows["run_plain"]["has_report"] is False

    ready_detail = client.get("/api/runs/run_ready").json()
    assert ready_detail["report"]["local_available"] is True
    assert ready_detail["run"]["report_local"] is True, "same meaning as the list row"
    assert client.get("/api/runs/run_shell").json()["run"]["report_local"] is False
    assert client.get("/api/runs/run_plain").json()["run"]["report_local"] is None
    shell_report = client.get("/api/runs/run_shell").json()["report"]
    assert shell_report["local_available"] is False and "has no report.json" in shell_report["reason"]
    status = client.get("/api/runs/run_shell/report-status").json()
    assert status == shell_report
    assert client.get("/api/reports/rep_run_shell").status_code == 404
    assert client.get("/api/reports/rep_run_ready").status_code == 200
    plain = client.get("/api/runs/run_plain/report-status").json()
    assert plain["has_report_step"] is False and plain["local_available"] is False


# ---------------------------------------------------------------------------
# 10. Label preview
# ---------------------------------------------------------------------------


def _seed_capture_run(root: Path, n: int = 40) -> None:
    from pipelines_v2.api import CaptureSpec, Dataset, Example, GenerationSpec
    from pipelines_v2.engine.toy import ToyEngine
    from pipelines_v2.operations.capture.sites import ResidualSite
    from pipelines_v2.workflow.specs import WorkflowSpec, WorkflowStep

    # The first five examples are all "pos": a five-row sample would report 100% pos.
    examples = [
        Example(key=f"ex{i}", prompt=f"Prompt {i}", labels={"class": "pos" if i < 10 else "neg", "score": float(i)})
        for i in range(n)
    ]
    workflow = WorkflowSpec(
        name="labels",
        steps=(
            WorkflowStep(
                name="cap",
                runner="capture",
                spec=CaptureSpec(
                    engine=ToyEngine(),
                    dataset=Dataset.from_examples(examples, name="tiny"),
                    sites=(ResidualSite(name="resid", site="post", layers=(0,)),),
                    generation=GenerationSpec(max_tokens=4),
                    prompt_metadata_builder=None,
                ),
            ),
        ),
    )
    local = FileCatalog(root=root)
    local.record_workflow_run(_run("run_labels", workflow.to_dict()))
    local.record_workflow_step(_step_record("run_labels", 0, "cap"))


def test_label_preview_tallies_the_full_materialized_dataset(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    _seed_capture_run(root, n=40)
    client, _app = _client(_dash(root))

    preview = client.get("/api/runs/run_labels/steps/cap/label-preview").json()   # default sample_size=5
    assert preview["available"] is True
    assert (preview["sampled_rows"], preview["total_rows"], preview["is_sample"]) == (40, 40, False)
    labels = {label["label_name"]: label for label in preview["labels"]}
    buckets = {bucket["value"]: bucket for bucket in labels["class"]["buckets"]}
    assert (buckets["pos"]["count"], buckets["neg"]["count"]) == (10, 30)
    assert buckets["pos"]["fraction"] == pytest.approx(0.25)
    assert labels["score"]["numeric_summary"]["max"] == 39.0
    assert len(preview["samples"]) == 5, "`sample_size` still bounds the sample rows"


def test_label_preview_marks_a_deferred_dataset_as_a_sample(monkeypatch) -> None:
    from pipelines_v2.dashboard import previews
    from pipelines_v2.data.datasets import Dataset, Example

    deferred = Dataset(examples=(), id="d", source={"kind": "postgres"}, fetch={"table": "t"})
    resolved_rows = [Example(key=f"ex{i}", prompt="p", labels={"class": "pos"}) for i in range(5)]

    class _Step:
        name = "cap"

    monkeypatch.setattr(previews.WorkflowSpec, "from_dict", classmethod(lambda cls, payload: object()))
    monkeypatch.setattr(previews, "_find_step", lambda spec, name: _Step())
    monkeypatch.setattr(previews, "_dataset_for_step", lambda spec, target, source: (_Step(), deferred, []))

    def materialize(rows):
        sampled = Dataset.from_examples(rows)
        return lambda dataset, sample_size, **kw: (sampled, None, sampled)

    run = _run("r", _payload([]))
    monkeypatch.setattr(previews, "_materialize_sample", materialize(resolved_rows))
    preview = previews.build_label_preview(run=run, target_step="cap", sample_size=5)
    assert (preview.sampled_rows, preview.total_rows, preview.is_sample) == (5, None, True)

    # Fewer rows than requested: the source has no more, so this is the whole dataset.
    monkeypatch.setattr(previews, "_materialize_sample", materialize(resolved_rows[:3]))
    preview = previews.build_label_preview(run=run, target_step="cap", sample_size=5)
    assert (preview.sampled_rows, preview.total_rows, preview.is_sample) == (3, 3, False)


# ---------------------------------------------------------------------------
# 11. Thread safety of the server caches
# ---------------------------------------------------------------------------


def test_server_caches_survive_concurrent_writers() -> None:
    from pipelines_v2.dashboard.caching import _TTLCache

    cache = _TTLCache(maxsize=128)
    errors: list[str] = []

    def worker(i: int) -> None:
        try:
            for k in range(20_000):
                cache.put((i, k % 300), k, 0.0005 if k % 3 else 5.0)
                cache.get((i, (k * 7) % 300))
                if k % 500 == 0:
                    cache.live_entries()
                    cache.prune()
                if k % 4999 == 0:
                    cache.clear()
        except Exception as exc:  # noqa: BLE001
            errors.append(repr(exc))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []
    assert len(cache._data) <= 128


def test_concurrent_requests_share_one_bundle_build(tmp_path: Path, monkeypatch) -> None:
    _trust_fresh_files(monkeypatch)
    from pipelines_v2.dashboard import server

    root = tmp_path / "catalog"
    local = FileCatalog(root=root)
    names = [f"s{i}" for i in range(8)]
    local.record_workflow_run(_run("run_c", _payload([_step(name, "probe") for name in names])))
    for index, name in enumerate(names):
        local.record_workflow_step(_step_record("run_c", index, name, status="failed"))
    client, app = _client(_dash(root))

    builds: list[int] = []
    real_build = server.build_run_detail

    def slow_build(*args, **kwargs):
        builds.append(1)
        time.sleep(0.05)
        return real_build(*args, **kwargs)

    monkeypatch.setattr(server, "build_run_detail", slow_build)
    statuses: list[int] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(8)

    def worker(i: int) -> None:
        try:
            barrier.wait()
            url = [f"/api/runs/run_c/steps/{names[i]}", f"/api/runs/run_c/steps/{names[i]}/result", "/api/runs/run_c/steps-detail", "/api/runs/run_c/live"][i % 4]
            statuses.append(client.get(url).status_code)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert not errors and statuses == [200] * 8
    assert len(builds) == 1, "eight concurrent requests build the bundle once"
    assert app.state.dashboard_runtime.reader.artifacts.stats()["scans"] == 1
    assert app.state.dashboard_runtime.run_bundle_building == {}


# ---------------------------------------------------------------------------
# 12. Side effects and exposure
# ---------------------------------------------------------------------------


def test_reads_never_write_to_the_catalog(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    _seed_running_run(root)
    _progress(root, "run_live", step="probe", status="running", stage="heartbeat", created_at=_iso(-5))
    before = _tree(root)
    client, _app = _client(_dash(root))

    assert client.get("/api/runs/unknown_run/report-status").status_code == 404
    for url in (
        "/api/runs/unknown_run", "/api/runs/unknown_run/live", "/api/runs/unknown_run/payload",
        "/api/runs/unknown_run/steps-detail", "/api/runs/unknown_run/steps/cap",
        "/api/runs/unknown_run/steps/cap/result", "/api/runs/unknown_run/steps/cap/dataset-preview",
        "/api/runs/unknown_run/steps/cap/label-preview", "/api/runs/unknown_run/steps/cap/prompt-preview",
        "/api/runs/../report-status", "/api/reports/unknown_artifact",
    ):
        assert client.get(url).status_code == 404, url
    for url in (
        "/api/runs", "/api/runs/run_live", "/api/runs/run_live/live", "/api/runs/run_live/payload",
        "/api/runs/run_live/report-status", "/api/runs/run_live/steps-detail", "/api/runs/run_live/steps/probe",
        "/api/runs/run_live/steps/probe/result", "/api/health", "/api/cache/stats",
    ):
        assert client.get(url).status_code == 200, url
    assert not (root / "workflow_steps" / "unknown_run").exists()
    assert _tree(root) == before, "no file or directory was created or modified by a read"


def test_reads_on_a_missing_catalog_root_create_nothing(tmp_path: Path) -> None:
    root = tmp_path / "not_created_yet"
    client, _app = _client(_dash(root))
    assert client.get("/api/runs").json() == {"runs": [], "total": 0, "warnings": []}
    assert client.get("/api/runs/unknown/report-status").status_code == 404
    assert client.get("/api/runs/unknown/live").status_code == 404
    assert not root.exists()


def test_unknown_api_paths_return_json_404_with_a_static_mount(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from pipelines_v2.dashboard.server import create_app

    static = tmp_path / "dist"
    static.mkdir()
    (static / "index.html").write_text("<html>dashboard shell</html>")
    (static / "app.js").write_text("console.log(1)")
    root = tmp_path / "catalog"
    FileCatalog(root=root)
    client = TestClient(create_app(catalog=_dash(root), static_dir=static))

    for url in ("/api/nope", "/api/runs/x/unknown-subresource", "/api/", "/api"):
        resp = client.get(url)
        assert resp.status_code == 404, url
        assert resp.headers["content-type"].startswith("application/json"), url
        assert "detail" in resp.json()
    assert client.post("/api/nope").status_code == 404
    assert client.post("/api/nope").headers["content-type"].startswith("application/json")

    # Page routes still fall back to the SPA shell, and assets are served.
    page = client.get("/runs/some-run")
    assert page.status_code == 200 and "dashboard shell" in page.text
    assert client.get("/app.js").status_code == 200
    assert client.get("/apiary").status_code == 200, "only the /api/ prefix is reserved"
    assert client.get("/api/health").json()["ok"] is True


def test_serve_reload_passes_an_import_string_and_factory(tmp_path: Path, monkeypatch) -> None:
    import uvicorn

    from pipelines_v2.dashboard import __main__ as cli
    from pipelines_v2.dashboard import server

    calls: list[tuple[Any, dict[str, Any]]] = []
    monkeypatch.setattr(uvicorn, "run", lambda app, **kwargs: calls.append((app, kwargs)))
    monkeypatch.delenv(server.SERVE_ARGS_ENV, raising=False)
    root = tmp_path / "catalog"
    FileCatalog(root=root).record_workflow_run(_run("run_x", _payload([_step("cap", "capture")])))

    assert cli.main(["serve", "--reload", "--port", "9999", "--local-catalog-root", str(root), "--stale-after-seconds", "45"]) == 0
    target, kwargs = calls[-1]
    assert target == "pipelines_v2.dashboard.server:create_app_from_env", "uvicorn needs an import string to reload"
    assert kwargs["factory"] is True and kwargs["reload"] is True and kwargs["port"] == 9999
    assert kwargs["reload_dirs"]

    # The factory rebuilds the same app from the environment.
    monkeypatch.setenv(server.SERVE_ARGS_ENV, os.environ[server.SERVE_ARGS_ENV])
    from fastapi.testclient import TestClient

    app = server.create_app_from_env()
    assert app.state.dashboard_runtime.stale_after_seconds == 45.0
    assert [row["run_id"] for row in TestClient(app).get("/api/runs").json()["runs"]] == ["run_x"]

    # Without --reload the app object is passed directly, with no reload flag.
    assert cli.main(["serve", "--local-catalog-root", str(root)]) == 0
    target, kwargs = calls[-1]
    assert not isinstance(target, str) and "reload" not in kwargs


def test_cors_allows_only_local_origins(tmp_path: Path) -> None:
    root = tmp_path / "catalog"
    FileCatalog(root=root)
    client, _app = _client(_dash(root))

    for origin in ("http://localhost:5173", "http://127.0.0.1:8765", "http://localhost", "https://localhost:3000", "http://[::1]:5173"):
        resp = client.get("/api/health", headers={"Origin": origin})
        assert resp.headers.get("access-control-allow-origin") == origin, origin
        preflight = client.options(
            "/api/cache/invalidate",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "content-type"},
        )
        assert preflight.status_code == 200 and preflight.headers.get("access-control-allow-origin") == origin

    for origin in ("http://evil.example", "http://localhost.evil.example", "http://127.0.0.1.evil.example:80", "null", "http://notlocalhost:5173"):
        resp = client.get("/api/health", headers={"Origin": origin})
        assert resp.status_code == 200, "a plain read still answers; the browser withholds it"
        assert "access-control-allow-origin" not in resp.headers, origin
        preflight = client.options(
            "/api/cache/invalidate",
            headers={"Origin": origin, "Access-Control-Request-Method": "POST"},
        )
        assert preflight.status_code == 400 and "access-control-allow-origin" not in preflight.headers
        # A state-changing request from a foreign origin is refused outright.
        blocked = client.post("/api/cache/invalidate", headers={"Origin": origin})
        assert blocked.status_code == 403, origin

    # Same-origin and non-browser callers are untouched.
    assert client.post("/api/cache/invalidate").status_code == 200
    assert client.post("/api/cache/invalidate", headers={"Origin": "http://testserver"}).status_code == 200
    assert client.post("/api/cache/invalidate", headers={"Origin": "http://localhost:5173"}).status_code == 200


class _Records(logging.Handler):
    """Collect log records directly. Earlier CLI tests can leave `pipelines_v2`
    with propagation off, and `caplog` then captures nothing."""

    def __init__(self) -> None:
        super().__init__(level=logging.WARNING)
        self.records: list[logging.LogRecord] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append(record)


def test_unset_postgres_env_falls_back_to_local_with_one_warning(tmp_path: Path, monkeypatch) -> None:
    from pipelines_v2.dashboard import catalog as catalog_module
    from pipelines_v2.dashboard.server import create_app

    monkeypatch.delenv("XENON_TEST_MISSING_PG_URL", raising=False)
    monkeypatch.setattr(
        catalog_module, "PostgresCatalog", lambda *a, **k: pytest.fail("no Postgres catalog for an unset variable")
    )
    root = tmp_path / "catalog"
    FileCatalog(root=root).record_workflow_run(_run("run_local", _payload([_step("cap", "capture")])))

    caplog = _Records()
    catalog_logger = logging.getLogger("pipelines_v2.dashboard.catalog")
    catalog_logger.addHandler(caplog)
    monkeypatch.setattr(catalog_logger, "disabled", False)
    try:
        app = create_app(local_root=root, catalog_postgres_env="XENON_TEST_MISSING_PG_URL")
        _assert_unset_env_falls_back(app, caplog)
    finally:
        catalog_logger.removeHandler(caplog)


def _assert_unset_env_falls_back(app, caplog) -> None:
    from fastapi.testclient import TestClient

    startup = [record.getMessage() for record in caplog.records if "XENON_TEST_MISSING_PG_URL" in record.getMessage()]
    assert len(startup) == 1 and "serving the local catalog only" in startup[0]
    dash = app.state.dashboard_catalog
    assert dash.pg is None and dash.postgres_env is None

    client = TestClient(app)
    resp = client.get("/api/runs")
    assert resp.status_code == 200
    body = resp.json()
    assert [row["run_id"] for row in body["runs"]] == ["run_local"]
    assert body["warnings"] == [startup[0]]
    assert client.get("/api/health").json()["warnings"] == [startup[0]]
    assert client.get("/api/runs/run_local").status_code == 200
    assert len([r for r in caplog.records if "XENON_TEST_MISSING_PG_URL" in r.getMessage()]) == 1, "warned once, not per request"
