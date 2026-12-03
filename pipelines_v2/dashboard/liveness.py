"""Read-side liveness for workflow runs.

A run record keeps the status `running` when its launching process dies. The
dashboard derives liveness from the progress files the orchestrator writes
under `{catalog root}/workflow_progress/` (see
`pipelines_v2.workflow.progress.FileWorkflowProgressStore`):

    workflow_progress/runs/{run_id}.json              run snapshot
    workflow_progress/steps/{run_id}/{step}.json      step snapshots
    workflow_progress/run_events/{run_id}.jsonl       run event stream
    workflow_progress/step_events/{run_id}/{step}.jsonl

The orchestrator emits a heartbeat for each running step every 30 seconds.
A run whose stored status is `running` is stale when its newest activity is
older than the threshold. This module only reads. It never creates files or
directories.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping

DEFAULT_STALE_AFTER_SECONDS = 120.0
# The CLI accepts both spellings of a cancelled run.
TERMINAL_RUN_STATUSES = frozenset({"completed", "failed", "cancelled", "canceled"})
STALE = "stale"

_EVENT_TAIL_LINE_BYTES = 768
_EVENT_FIELDS = ("created_at", "step_name", "status", "stage", "message")


def parse_timestamp(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp. A naive value is read as UTC."""
    if not isinstance(value, str) or not value:
        return None
    text = value.strip()
    if text.endswith(("Z", "z")):
        text = text[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


def newest_timestamp(values: Iterable[Any]) -> str | None:
    """Return the newest parseable timestamp, in its original spelling."""
    best: tuple[datetime, str] | None = None
    for value in values:
        parsed = parse_timestamp(value)
        if parsed is None:
            continue
        if best is None or parsed > best[0]:
            best = (parsed, str(value))
    return best[1] if best is not None else None


@dataclass(frozen=True, slots=True)
class RunProgress:
    """Progress snapshots for one run."""

    run_snapshot: Mapping[str, Any] | None = None
    step_snapshots: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)

    @property
    def newest_created_at(self) -> str | None:
        values: list[Any] = [snapshot.get("created_at") for snapshot in self.step_snapshots.values()]
        if self.run_snapshot is not None:
            values.append(self.run_snapshot.get("created_at"))
        return newest_timestamp(values)


EMPTY_PROGRESS = RunProgress()


def progress_signature(root: Path, run_id: str) -> tuple[int, int] | None:
    """Return a cheap change marker for the snapshots of one run.

    Snapshots are replaced atomically, which updates the mtime of the
    directory that holds them. Returns None when the run has no snapshots.
    """
    base = Path(root) / "workflow_progress"
    run_mtime = _mtime_ns(base / "runs" / f"{run_id}.json")
    steps_mtime = _mtime_ns(base / "steps" / run_id)
    if run_mtime is None and steps_mtime is None:
        return None
    return (run_mtime or 0, steps_mtime or 0)


def read_progress(root: Path, run_id: str) -> RunProgress:
    """Read the run snapshot and every step snapshot of one run."""
    base = Path(root) / "workflow_progress"
    run_snapshot = _read_json_object(base / "runs" / f"{run_id}.json")
    step_snapshots: dict[str, Mapping[str, Any]] = {}
    steps_dir = base / "steps" / run_id
    try:
        entries = sorted(
            (entry for entry in os.scandir(steps_dir) if entry.name.endswith(".json")),
            key=lambda entry: entry.name,
        )
    except OSError:
        entries = []
    for entry in entries:
        payload = _read_json_object(Path(entry.path))
        if payload is None:
            continue
        step_name = payload.get("step_name")
        if step_name:
            step_snapshots[str(step_name)] = payload
    if run_snapshot is None and not step_snapshots:
        return EMPTY_PROGRESS
    return RunProgress(run_snapshot=run_snapshot, step_snapshots=step_snapshots)


@dataclass(frozen=True, slots=True)
class RunLiveness:
    """Derived liveness of one run."""

    status: str
    display_status: str
    is_stale: bool
    last_activity_at: str | None
    last_activity_source: str | None  # "progress" | "step_record" | "started_at" | "finished_at"


def derive_run_liveness(
    *,
    status: str,
    started_at: str | None,
    finished_at: str | None = None,
    progress: RunProgress | None = None,
    step_timestamps: Iterable[Any] = (),
    now: datetime | None = None,
    stale_after_seconds: float = DEFAULT_STALE_AFTER_SECONDS,
) -> RunLiveness:
    """Derive `display_status`, `is_stale`, and `last_activity_at` for a run.

    Activity is the newest `created_at` of the progress snapshots. Without
    snapshots it is the newest step-record timestamp, then `started_at`.
    Only a run whose stored status is `running` can be stale.
    """
    last_activity: str | None = None
    source: str | None = None
    if progress is not None:
        last_activity = progress.newest_created_at
        if last_activity is not None:
            source = "progress"
    if last_activity is None:
        last_activity = newest_timestamp(step_timestamps)
        if last_activity is not None:
            source = "step_record"
    if last_activity is None and started_at:
        last_activity = started_at
        source = "started_at"
    normalized = str(status or "").lower()
    is_stale = False
    if normalized == "running":
        parsed = parse_timestamp(last_activity)
        current = now or datetime.now(timezone.utc)
        # A run with no readable timestamp at all cannot prove it is alive.
        is_stale = parsed is None or (current - parsed).total_seconds() > stale_after_seconds
    elif normalized in TERMINAL_RUN_STATUSES and finished_at:
        newest = newest_timestamp([last_activity, finished_at])
        if newest == finished_at and newest != last_activity:
            last_activity, source = finished_at, "finished_at"
    return RunLiveness(
        status=status,
        display_status=STALE if is_stale else status,
        is_stale=is_stale,
        last_activity_at=last_activity,
        last_activity_source=source,
    )


def step_display_status(step_status: str | None, *, run_status: str | None, run_is_stale: bool) -> str:
    """Return the status to show for a step.

    A step that still reads `running` cannot be running when its run is
    stale or terminal.
    """
    status = str(step_status or "")
    if status.lower() == "running" and (
        run_is_stale or str(run_status or "").lower() in TERMINAL_RUN_STATUSES
    ):
        return STALE
    return status


def step_record_timestamps(step_records: Iterable[Any]) -> list[Any]:
    values: list[Any] = []
    for record in step_records:
        values.append(getattr(record, "started_at", None))
        values.append(getattr(record, "finished_at", None))
    return values


def tail_events(root: Path, run_id: str, limit: int) -> list[dict[str, Any]]:
    """Return the newest `limit` progress events of one run, newest first.

    Merges the run event stream with every step event stream. Only the tail
    of each file is read. Events are ordered by `created_at`: the `sequence`
    field restarts when a run is resumed in a new process.
    """
    if limit <= 0:
        return []
    base = Path(root) / "workflow_progress"
    paths: list[Path] = []
    run_events = base / "run_events" / f"{run_id}.jsonl"
    if run_events.is_file():
        paths.append(run_events)
    try:
        paths.extend(
            Path(entry.path)
            for entry in os.scandir(base / "step_events" / run_id)
            if entry.name.endswith(".jsonl")
        )
    except OSError:
        pass
    collected: list[tuple[datetime, int, dict[str, Any]]] = []
    for path in paths:
        for event in _tail_jsonl(path, limit):
            parsed = parse_timestamp(event.get("created_at"))
            if parsed is None:
                continue
            sequence = event.get("sequence")
            collected.append((parsed, int(sequence) if isinstance(sequence, int) else 0, event))
    collected.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [{name: event.get(name) for name in _EVENT_FIELDS} for _ts, _seq, event in collected[:limit]]


def _tail_jsonl(path: Path, limit: int) -> list[dict[str, Any]]:
    """Parse up to `limit` events from the end of a JSONL file, oldest first.

    Reads a window at the end of the file and widens it only when it holds
    fewer than `limit` parseable lines. A partially written last line is
    skipped; the next poll reads it complete.
    """
    try:
        with path.open("rb") as handle:
            size = os.fstat(handle.fileno()).st_size
            window = min(size, max(4096, limit * _EVENT_TAIL_LINE_BYTES))
            while True:
                handle.seek(size - window)
                lines = handle.read(window).split(b"\n")
                if window < size:
                    # The first piece starts mid-line. Drop it.
                    lines = lines[1:]
                events: list[dict[str, Any]] = []
                for line in reversed(lines):
                    if not line.strip():
                        continue
                    try:
                        payload = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(payload, dict):
                        events.append(payload)
                        if len(events) >= limit:
                            break
                if len(events) >= limit or window >= size:
                    break
                window = min(size, window * 2)
    except OSError:
        return []
    events.reverse()
    return events


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _mtime_ns(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None
