"""FastAPI read-only server for the pipelines_v2 dashboard."""

from __future__ import annotations

import dataclasses
import json
import os
import threading
import time as time_mod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

from pipelines_v2.cli import (
    _build_report_spec_from_run,
    _report_artifact_store_for_run,
)
from pipelines_v2.core.config import load_workspace_config
from pipelines_v2.dashboard.caching import _MISS, CachedCatalog, SingleFlight, _TTLCache, is_racy_mtime
from pipelines_v2.dashboard.catalog import DashboardCatalog, build_catalog
from pipelines_v2.dashboard.liveness import (
    DEFAULT_STALE_AFTER_SECONDS,
    EMPTY_PROGRESS,
    TERMINAL_RUN_STATUSES,
    RunLiveness,
    RunProgress,
    derive_run_liveness,
    step_display_status,
    step_record_timestamps,
)
from pipelines_v2.dashboard.local_reads import LocalCatalogReader
from pipelines_v2.dashboard.models import (
    DatasetPreview,
    LabelPreview,
    LiveEvent,
    LiveStep,
    PayloadStripInfo,
    PromptPreview,
    ReportDetail,
    ReportGenerationResponse,
    ResultPreview,
    RunDetail,
    RunLive,
    RunPayload,
    RunReportStatus,
    RunsResponse,
    RunSummary,
    StepDetail,
    StepDetailList,
)
from pipelines_v2.dashboard.pg import _is_retryable_connection_error
from pipelines_v2.dashboard.normalize import (
    RunSkeleton,
    apply_liveness,
    build_run_detail,
    build_run_skeleton,
    step_counts_from_histogram,
)
from pipelines_v2.dashboard.payload import (
    StripStats,
    stats_from_payload,
    step_has_stripped_examples,
    strip_payload_examples,
)
from pipelines_v2.dashboard.previews import (
    DEFAULT_SAMPLE_SIZE,
    build_dataset_preview,
    build_label_preview,
    clear_resolved_dataset_cache,
    dataset_origin_step_name,
)
from pipelines_v2.dashboard.prompt_preview import build_prompt_preview, clear_tokenizer_cache
from pipelines_v2.dashboard.result_preview import read_result_payload
from pipelines_v2.dashboard.reports import (
    ReportUnavailable,
    build_report_detail,
    report_is_local,
    resolve_report_root,
    safe_asset_path,
)
from pipelines_v2.dashboard.step_detail import build_step_detail_from_run_detail
from pipelines_v2.reporting.workflow import resolve_report_step
from pipelines_v2.runtime.local import LocalRunner
from pipelines_v2.storage.composite import CompositeCatalog
from pipelines_v2.storage.local import FileCatalog, NullCatalog
from pipelines_v2.storage.postgres import PostgresCatalog
from pipelines_v2.workflow.records import WorkflowStepContext, WorkflowStepRecord
from pipelines_v2.workflow.specs import WorkflowSpec, WorkflowStep

if TYPE_CHECKING:
    from fastapi import FastAPI

try:  # FastAPI resolves endpoint annotations against the module globals.
    from fastapi import Response as _FastAPIResponse
except ImportError:  # pragma: no cover - the `dashboard` extra is not installed
    _FastAPIResponse = Any  # type: ignore[assignment,misc]


# Browsers on this machine only. The server has no authentication and can
# load models and generate text, so another site must not be able to call it.
LOCAL_ORIGIN_REGEX = r"^https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?$"

# Environment variable that carries `create_app` arguments to the app factory
# uvicorn imports when `serve --reload` is used.
SERVE_ARGS_ENV = "XENON_DASHBOARD_SERVE_ARGS"

# Cache lifetimes (seconds).
_RUNS_RESPONSE_TTL = 2.0        # finished /api/runs responses (burst coalescing)
_PG_LIST_TTL = 15.0             # Postgres part of the run list
_PG_FAILURE_TTL = 15.0          # remembered Postgres list failure
_LOCAL_BUNDLE_TTL = 300.0       # local bundles are validated by file mtime on each read
_REMOTE_ACTIVE_TTL = 5.0        # bundles with a remote source, run not finished
_REMOTE_TERMINAL_TTL = 30.0     # bundles with a remote source, run finished
_REMOTE_CORE_TTL = 300.0        # stripped payload of a remote run (the payload is immutable)
_RACY_TTL = 1.0                 # anything keyed on a file that changed moments ago
_LIVE_TTL = 1.0                 # /live responses
_REPORT_LOCAL_TTL = 30.0        # report availability of a list row
_PG_COOLDOWN_SECONDS = 15.0     # Postgres is skipped this long after a connection failure


class PostgresUnavailable(RuntimeError):
    """Raised instead of calling Postgres while it is marked unreachable."""


class _PgGuard:
    """Proxy for the dashboard pg pool that fails fast while Postgres is down.

    A call that fails with a connection error marks Postgres unreachable for
    a short time. Until then every call raises at once, so a request for
    local data does not wait for one connection timeout per query.
    """

    def __init__(self, pg: Any, *, cooldown_seconds: float = _PG_COOLDOWN_SECONDS) -> None:
        self._pg = pg
        self._cooldown_seconds = cooldown_seconds
        self._down_until = 0.0
        self._last_error = ""

    @property
    def available(self) -> bool:
        return time_mod.monotonic() >= self._down_until

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._pg, name)
        if not callable(attr) or name in {"stats", "close"}:
            return attr

        def call(*args: Any, **kwargs: Any) -> Any:
            if not self.available:
                raise PostgresUnavailable(self._last_error)
            try:
                return attr(*args, **kwargs)
            except Exception as exc:
                if isinstance(exc, (ConnectionError, TimeoutError, OSError)) or _is_retryable_connection_error(exc):
                    self._last_error = f"{type(exc).__name__}: {_short(exc)}"
                    self._down_until = time_mod.monotonic() + self._cooldown_seconds
                raise

        return call


@dataclass(slots=True)
class _RunCore:
    """A run record with a stripped payload, plus what derives from the payload."""

    run: Any
    skeleton: RunSkeleton
    strip: PayloadStripInfo | None
    origin: str                                  # "local" | "pg" | "composite" | "raw"
    file_signature: tuple[int, int] | None = None


@dataclass(slots=True)
class _RunBundle:
    run: Any                                     # payload is stripped of dataset examples
    step_records: list[Any]
    run_detail: RunDetail                        # liveness fields are applied per request
    read_catalog: Any
    origin: str = "local"
    signature: tuple[Any, ...] | None = None     # (run file signature, steps dir mtime) for a local run
    skeleton: RunSkeleton | None = None
    strip: PayloadStripInfo | None = None
    manifests: dict[str, Any] | None = None
    manifest_lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass(frozen=True, slots=True)
class _CatalogSource:
    name: str
    catalog: Any


@dataclass(slots=True)
class _DashboardAppState:
    runs_cache: _TTLCache = field(default_factory=lambda: _TTLCache(maxsize=64))
    pg_list_cache: _TTLCache = field(default_factory=lambda: _TTLCache(maxsize=64))
    run_bundle_cache: _TTLCache = field(default_factory=lambda: _TTLCache(maxsize=128))
    run_core_cache: _TTLCache = field(default_factory=lambda: _TTLCache(maxsize=128))
    live_cache: _TTLCache = field(default_factory=lambda: _TTLCache(maxsize=256))
    report_local_cache: _TTLCache = field(default_factory=lambda: _TTLCache(maxsize=1024))
    run_bundle_building: dict[str, threading.Event] = field(default_factory=dict)
    run_bundle_lock: threading.Lock = field(default_factory=threading.Lock)
    core_flight: SingleFlight = field(default_factory=SingleFlight)
    runs_cache_maxsize: int = 64
    run_bundle_cache_maxsize: int = 128
    reader: LocalCatalogReader | None = None
    read_catalog: Any = None
    pg: Any = None                               # `_PgGuard` around the dashboard pg pool, or None
    stale_after_seconds: float = DEFAULT_STALE_AFTER_SECONDS

    def __post_init__(self) -> None:
        self.runs_cache.maxsize = self.runs_cache_maxsize
        self.pg_list_cache.maxsize = self.runs_cache_maxsize
        self.run_bundle_cache.maxsize = self.run_bundle_cache_maxsize
        self.run_core_cache.maxsize = self.run_bundle_cache_maxsize


@dataclass(frozen=True, slots=True)
class _DashboardReadCatalog:
    """Read view over every source the dashboard can read, in priority order."""

    sources: tuple[_CatalogSource, ...]

    def load_workflow_run(self, run_id: str) -> Any | None:
        """Return the full run record from the first source that has it."""
        for source in self.sources:
            catalog = source.catalog
            loader = getattr(catalog, "load_workflow_run", None)
            if not callable(loader):
                continue
            try:
                record = loader(run_id)
            except Exception:
                continue
            if record is not None:
                return record
        return None

    def list_workflow_steps(self, run_id: str) -> list[Any]:
        candidates: list[tuple[str, list[Any]]] = []
        for source in self.sources:
            catalog = source.catalog
            lister = getattr(catalog, "list_workflow_steps", None)
            if not callable(lister):
                continue
            try:
                records = list(lister(run_id))
            except Exception:
                continue
            if records:
                candidates.append((source.name, records))
        return _merge_step_records(candidates)

    def load_artifact(self, artifact_id: str) -> Any | None:
        for source in self.sources:
            catalog = source.catalog
            loader = getattr(catalog, "load_artifact", None)
            if not callable(loader):
                continue
            try:
                manifest = loader(artifact_id)
            except Exception:
                continue
            if manifest is not None:
                return manifest
        return None

    def find_artifact_for_workflow_step(
        self,
        *,
        run_id: str,
        workflow_step_key: str,
    ) -> Any | None:
        best: tuple[tuple[str, int], Any] | None = None
        for source in self.sources:
            catalog = source.catalog
            finder = getattr(catalog, "find_artifact_for_workflow_step", None)
            if not callable(finder):
                continue
            try:
                manifest = finder(run_id=run_id, workflow_step_key=workflow_step_key)
            except Exception:
                continue
            if manifest is not None:
                key = _artifact_source_sort_key(manifest, source.name)
                if best is None or key > best[0]:
                    best = (key, manifest)
        return best[1] if best is not None else None

    def source(self, name: str) -> Any | None:
        return next((source.catalog for source in self.sources if source.name == name), None)

    def fallback_sources(self) -> tuple[_CatalogSource, ...]:
        return tuple(source for source in self.sources if source.name in {"composite", "raw"})


_STEP_STATUS_PRIORITY = {
    "failed": 60,
    "completed": 50,
    "reused": 45,
    "running": 30,
    "pending": 10,
}

_SOURCE_PRIORITY = {
    "local": 40,
    "pg": 30,
    "composite": 20,
    "raw": 10,
}


def _step_record_sort_key(record: Any, source_name: str) -> tuple[str, int, int, int, int]:
    status = str(getattr(record, "status", "") or "").lower()
    latest_timestamp = str(
        getattr(record, "finished_at", None)
        or getattr(record, "started_at", None)
        or ""
    )
    completeness = sum(
        1
        for value in (
            getattr(record, "artifact_id", None),
            getattr(record, "artifact_kind", None),
            getattr(record, "runtime_app_id", None),
            getattr(record, "reused_from_run_id", None),
            getattr(record, "reused_from_artifact_id", None),
        )
        if value
    )
    return (
        latest_timestamp,
        _STEP_STATUS_PRIORITY.get(status, 0),
        int(bool(getattr(record, "artifact_id", None))),
        completeness,
        _SOURCE_PRIORITY.get(source_name, 0),
    )


def _merge_step_records(candidates: list[tuple[str, list[Any]]]) -> list[Any]:
    merged: dict[tuple[str, str], tuple[tuple[str, int, int, int, int], Any]] = {}
    for source_name, records in candidates:
        for record in records:
            key = (str(getattr(record, "run_id", "")), str(getattr(record, "step_name", "")))
            candidate_key = _step_record_sort_key(record, source_name)
            current = merged.get(key)
            if current is None or candidate_key > current[0]:
                merged[key] = (candidate_key, record)
    return sorted(
        (record for _sort_key, record in merged.values()),
        key=lambda record: (getattr(record, "step_index", 0), getattr(record, "step_name", "")),
    )


def _artifact_source_sort_key(manifest: Any, source_name: str) -> tuple[str, int]:
    return (
        str(getattr(manifest, "created_at", "") or ""),
        _SOURCE_PRIORITY.get(source_name, 0),
    )


def create_app_from_env() -> "FastAPI":
    """App factory for `uvicorn --reload`.

    uvicorn can reload only an app it imports by name. `serve --reload`
    stores the `create_app` arguments in an environment variable and points
    uvicorn at this factory.
    """
    raw = os.environ.get(SERVE_ARGS_ENV)
    kwargs: dict[str, Any] = json.loads(raw) if raw else {}
    for key in ("local_root", "static_dir"):
        if kwargs.get(key) is not None:
            kwargs[key] = Path(kwargs[key])
    return create_app(**kwargs)


def create_app(
    *,
    catalog: DashboardCatalog | None = None,
    local_root: Path | str | None = None,
    catalog_postgres_env: str | None = None,
    static_dir: Path | str | None = None,
    cache_list_ttl: float = 15.0,
    cache_hot_ttl: float = 15.0,
    cache_cold_ttl: float = 3600.0,
    cache_maxsize: int = 2048,
    stale_after_seconds: float = DEFAULT_STALE_AFTER_SECONDS,
) -> "FastAPI":
    """Build the FastAPI application.

    `catalog` takes precedence; otherwise one is constructed from the
    `local_root` / `catalog_postgres_env` kwargs. `static_dir` optionally
    serves a prebuilt frontend bundle (e.g. `dashboard/dist`). Cache TTLs
    flow through to `build_catalog`'s `CachedCatalog` wrapper. A run whose
    stored status is `running` is reported stale after `stale_after_seconds`
    without recorded activity.
    """
    # Imported lazily so the pipelines_v2 package stays importable without the
    # optional `dashboard` dependency set.
    from contextlib import asynccontextmanager

    from fastapi import FastAPI, HTTPException, Query
    from fastapi.middleware.cors import CORSMiddleware

    workspace_config = load_workspace_config()
    dash = catalog or build_catalog(
        local_root=local_root,
        catalog_postgres_env=catalog_postgres_env,
        list_ttl=cache_list_ttl,
        hot_ttl=cache_hot_ttl,
        cold_ttl=cache_cold_ttl,
        cache_maxsize=cache_maxsize,
    )
    runtime_state = _DashboardAppState(
        runs_cache_maxsize=max(16, min(128, cache_maxsize // 32 or 16)),
        run_bundle_cache_maxsize=max(32, min(256, cache_maxsize // 8 or 32)),
        stale_after_seconds=float(stale_after_seconds),
    )
    _attach_readers(runtime_state, dash)
    reader = runtime_state.reader

    @asynccontextmanager
    async def lifespan(_app):  # noqa: ARG001 - standard FastAPI lifespan signature
        try:
            yield
        finally:
            dash.close()

    app = FastAPI(
        title="pipelines_v2 dashboard",
        description="Read-only observability for pipelines_v2 workflow runs.",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.dashboard_runtime = runtime_state
    app.state.dashboard_catalog = dash

    # The Vite dev server runs on a different port, so cross-origin calls from
    # this machine are allowed. No other origin is: the server has no
    # authentication. Same-origin use needs no CORS headers and is unaffected.
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=LOCAL_ORIGIN_REGEX,
        allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )

    # Request timing middleware — logs every request with wall-clock duration
    # so we can tell what's slow. Also surfaces timing as an X-Response-Time
    # header visible in browser dev tools.
    import logging as _logging
    import re as _re
    import time as _time

    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request as _Request
    from starlette.responses import JSONResponse as _JSONResponse
    from starlette.responses import Response as _Response

    _perf_log = _logging.getLogger("pipelines_v2.dashboard.perf")
    _perf_log.setLevel(_logging.DEBUG)
    if not _perf_log.handlers:
        _handler = _logging.StreamHandler()
        _handler.setFormatter(_logging.Formatter("[perf] %(message)s"))
        _perf_log.addHandler(_handler)

    _local_origin = _re.compile(LOCAL_ORIGIN_REGEX)

    class _TimingMiddleware(BaseHTTPMiddleware):
        async def dispatch(self, request: _Request, call_next):  # type: ignore[override]
            t0 = _time.perf_counter()
            # CORS only stops a browser from reading a response. A request
            # that changes state must not run for a foreign origin at all.
            if request.method not in {"GET", "HEAD", "OPTIONS"}:
                origin = request.headers.get("origin")
                if origin and not _local_origin.match(origin) and not _same_origin(origin, request):
                    return _JSONResponse(
                        {"detail": f"Origin {origin!r} is not allowed to call this server."},
                        status_code=403,
                    )
            response: _Response = await call_next(request)
            dt = _time.perf_counter() - t0
            ms = dt * 1000
            response.headers["X-Response-Time"] = f"{ms:.1f}ms"
            level = (
                _logging.WARNING if ms > 2000
                else _logging.INFO if ms > 200
                else _logging.DEBUG
            )
            _perf_log.log(
                level,
                "%s %s → %d in %.1fms",
                request.method,
                request.url.path,
                response.status_code,
                ms,
            )
            return response

    app.add_middleware(_TimingMiddleware)

    def _now() -> datetime:
        return datetime.now(timezone.utc)

    def _progress_for(run_id: str) -> RunProgress:
        if reader is None:
            return EMPTY_PROGRESS
        return reader.read_progress(run_id)

    def _liveness_for(bundle: _RunBundle, progress: RunProgress | None = None) -> RunLiveness:
        run = bundle.run
        return derive_run_liveness(
            status=run.status,
            started_at=run.started_at,
            finished_at=run.finished_at,
            progress=progress if progress is not None else _progress_for(run.run_id),
            step_timestamps=step_record_timestamps(bundle.step_records),
            now=_now(),
            stale_after_seconds=runtime_state.stale_after_seconds,
        )

    def _detail_for(bundle: _RunBundle) -> RunDetail:
        """Run detail with the liveness fields of this moment applied."""
        return apply_liveness(bundle.run_detail, _liveness_for(bundle))

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {"ok": True, "catalog": dash.identity(), "warnings": list(dash.warnings)}

    @app.get("/api/runs", response_model=RunsResponse)
    def list_runs(
        status: str | None = Query(default=None),
        workflow_name: str | None = Query(default=None),
        limit: int | None = Query(default=100, ge=1, le=1000),
    ) -> RunsResponse:
        cache_key = (status, workflow_name, limit)
        cached = runtime_state.runs_cache.get(cache_key)
        if cached is not _MISS:
            return cached

        t0 = _time.perf_counter()
        warnings: list[str] = list(dash.warnings)

        # Postgres part: lightweight rows, step histograms, report flags.
        # Cached on its own so the local part stays fresh between refreshes.
        pg_part: _PgListPart | None = None
        if runtime_state.pg is not None:
            pg_cached = runtime_state.pg_list_cache.get(cache_key)
            if pg_cached is _MISS:
                try:
                    pg_cached = _load_pg_list_part(
                        runtime_state.pg, workflow_name=workflow_name, status=status, limit=limit
                    )
                    runtime_state.pg_list_cache.put(cache_key, pg_cached, _PG_LIST_TTL)
                except Exception as exc:
                    _perf_log.warning("/api/runs: Postgres list FAILED: %s", exc)
                    reason = _short(exc) if isinstance(exc, PostgresUnavailable) else f"{type(exc).__name__}: {_short(exc)}"
                    pg_cached = f"Postgres catalog is unreachable ({reason}); showing local runs only."
                    # Remember the failure so each poll does not wait for a
                    # connection timeout again.
                    runtime_state.pg_list_cache.put(cache_key, pg_cached, _PG_FAILURE_TTL)
            if isinstance(pg_cached, _PgListPart):
                pg_part = pg_cached
                warnings.extend(pg_part.warnings)
            else:
                warnings.append(str(pg_cached))

        now = _now()
        summaries: list[RunSummary] = []
        seen: set[str] = set()
        local_rows = _local_summary_rows(reader, workflow_name=workflow_name, status=status)
        local_by_id = {str(row.get("run_id")): row for row in local_rows}
        if pg_part is not None:
            for row in pg_part.rows:
                run_id = row["run_id"]
                seen.add(run_id)
                local_row = local_by_id.get(run_id)
                declared = row.get("step_total")
                if not declared and local_row is not None:
                    declared = local_row.get("step_total")
                summaries.append(
                    _summary_from_light(
                        row,
                        pg_part.counts.get(run_id, {}),
                        report_local=pg_part.report_local.get(run_id),
                        declared_total=int(declared) if declared else None,
                    )
                )
        summaries.extend(
            _summary_from_local_light(row) for run_id, row in local_by_id.items() if run_id not in seen
        )
        if pg_part is not None and pg_part.all_run_ids is not None:
            total = len(set(pg_part.all_run_ids) | set(local_by_id))
        else:
            total = len(summaries)
        summaries.sort(key=lambda s: (s.started_at, s.run_id), reverse=True)
        if limit is not None:
            summaries = summaries[:limit]

        # Derived fields, for the returned rows only.
        finished: list[RunSummary] = []
        for summary in summaries:
            is_local = summary.run_id in local_by_id
            remote_activity = pg_part.last_activity.get(summary.run_id) if pg_part is not None else None
            liveness = _row_liveness(
                summary,
                reader=reader if is_local else None,
                extra_timestamps=(remote_activity,),
                now=now,
                stale_after_seconds=runtime_state.stale_after_seconds,
            )
            update = {
                "display_status": liveness.display_status,
                "is_stale": liveness.is_stale,
                "last_activity_at": liveness.last_activity_at,
                "last_activity_source": liveness.last_activity_source,
            }
            if not summary.has_report:
                update["report_local"] = None
            elif is_local and not summary.report_local:
                update["report_local"] = _local_report_available(runtime_state, reader, summary.run_id)
            elif summary.report_local is None:
                update["report_local"] = False
            finished.append(summary.model_copy(update=update))

        result = RunsResponse(runs=finished, total=total, warnings=warnings)
        _perf_log.debug(
            "/api/runs: %d of %d runs in %.1fms (pg=%s)",
            len(finished), total, (_time.perf_counter() - t0) * 1000, pg_part is not None,
        )
        runtime_state.runs_cache.put(cache_key, result, _RUNS_RESPONSE_TTL)
        if pg_part is not None and pg_part.fresh:
            pg_part.fresh = False
            # Pre-warm run bundle cache for the most recent runs so they're
            # instant when the user clicks. Fire-and-forget in background.
            _prewarm_run_bundles(runtime_state, dash, [s.run_id for s in finished[:10]])
        return result

    @app.get("/api/runs/{run_id}/report-status", response_model=RunReportStatus)
    def report_status(run_id: str) -> RunReportStatus:
        """Report availability for one run. 404 for an unknown run.

        Reads the run through the cached bundle (stripped payload), so it
        never loads embedded datasets and never writes to the catalog.
        """
        bundle = _load_run_bundle(runtime_state, dash, run_id)
        return _build_run_report_status(bundle.read_catalog, bundle.run_detail)

    @app.get("/api/runs/{run_id}/live", response_model=RunLive)
    def run_live(
        run_id: str,
        response: _FastAPIResponse,
        events: int = Query(default=40, ge=0, le=200),
    ) -> RunLive:
        """Cheap progress view for polling.

        Joins the step records with the progress snapshots and the tail of
        the progress event streams. The workflow payload is not re-read: the
        declared steps come from the cached bundle.
        """
        response.headers["Cache-Control"] = "no-store"
        cache_key = (run_id, events)
        cached = runtime_state.live_cache.get(cache_key)
        if cached is not _MISS:
            return cached
        bundle = _load_run_bundle(runtime_state, dash, run_id)
        progress = _progress_for(run_id)
        liveness = _liveness_for(bundle, progress)
        detail = bundle.run_detail
        steps: list[LiveStep] = []
        for step in detail.steps:
            snapshot = progress.step_snapshots.get(step.step_name) or {}
            metrics = snapshot.get("metrics")
            steps.append(
                LiveStep(
                    step_name=step.step_name,
                    step_index=step.step_index,
                    spec_kind=step.spec_kind,
                    family=step.family,
                    status=step.status,
                    display_status=step_display_status(
                        step.status, run_status=liveness.status, run_is_stale=liveness.is_stale
                    ),
                    started_at=step.started_at,
                    finished_at=step.finished_at,
                    stage=_optional_str(snapshot.get("stage")),
                    message=_optional_str(snapshot.get("message")),
                    metrics=dict(metrics) if isinstance(metrics, Mapping) else {},
                    runtime_app_id=_optional_str(snapshot.get("runtime_app_id")) or step.runtime_app_id,
                    runtime_kind=_optional_str(snapshot.get("runtime_kind")),
                    last_event_at=_optional_str(snapshot.get("created_at")),
                )
            )
        event_rows = reader.tail_events(run_id, events) if reader is not None and events > 0 else []
        run = bundle.run
        result = RunLive(
            run_id=run.run_id,
            workflow_name=run.workflow_name,
            status=run.status,
            display_status=liveness.display_status,
            is_stale=liveness.is_stale,
            last_activity_at=liveness.last_activity_at,
            last_activity_source=liveness.last_activity_source,
            stale_after_seconds=runtime_state.stale_after_seconds,
            started_at=run.started_at,
            finished_at=run.finished_at,
            error=run.error,
            step_counts=detail.run.step_counts,
            steps=steps,
            events=[LiveEvent(**row) for row in event_rows],
            server_time=_now().isoformat(),
            progress_available=progress.run_snapshot is not None or bool(progress.step_snapshots),
        )
        runtime_state.live_cache.put(cache_key, result, _LIVE_TTL)
        return result

    @app.get("/api/runs/{run_id}/payload", response_model=RunPayload)
    def get_run_payload(run_id: str) -> RunPayload:
        """The workflow payload for the raw view, without dataset examples."""
        bundle = _load_run_bundle(runtime_state, dash, run_id)
        return RunPayload(
            run_id=run_id,
            workflow_payload=bundle.run_detail.workflow_payload,
            payload_stripped=bundle.strip,
        )

    @app.get("/api/runs/{run_id}", response_model=RunDetail)
    def get_run(run_id: str) -> RunDetail:
        bundle = _load_run_bundle(runtime_state, dash, run_id)
        detail = _detail_for(bundle)
        report = _build_run_report_status(bundle.read_catalog, detail)
        # Same meaning as on a list row: null without a report step.
        run = detail.run.model_copy(
            update={"report_local": report.local_available if report.has_report_step else None}
        )
        return detail.model_copy(update={"run": run, "report": report})

    @app.post("/api/runs/{run_id}/report", response_model=ReportGenerationResponse)
    def generate_report(run_id: str, step_name: str | None = Query(default=None)) -> ReportGenerationResponse:
        bundle = _load_run_bundle(runtime_state, dash, run_id)
        try:
            # The stripped payload is enough here: a report reads artifacts,
            # not the embedded dataset examples.
            workflow = WorkflowSpec.from_dict(dict(bundle.run.workflow_payload))
            report_step = resolve_report_step(workflow, step_name=step_name)
            report_spec = _build_report_spec_from_run(
                run=bundle.run,
                report_step=report_step,
                workflow_catalog=bundle.read_catalog,
                local_cache_root=None,
            )
            if not report_spec.output_dir:
                raise HTTPException(
                    status_code=400,
                    detail=f"Report step {report_step.name!r} has no output_dir and cannot be materialized locally.",
                )
            runner = LocalRunner(
                artifacts=_report_artifact_store_for_run(
                    run=bundle.run,
                    report_step=report_step,
                    workflow_catalog=bundle.read_catalog,
                    fallback_root=dash.local_root / "_generated_report_artifacts",
                    local_cache_root=None,
                ),
                catalog=dash.local,
            )
            context = _workflow_step_context(
                run=bundle.run,
                workflow=workflow,
                report_step=report_step,
                existing_record=_step_record_by_name(bundle.step_records).get(report_step.name),
            )
            artifact = runner.run(report_spec, workflow_context=context)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        _mirror_generated_report_to_local_catalog(
            dash=dash,
            bundle=bundle,
            report_step=report_step,
            artifact_id=artifact.id,
            artifact_kind=artifact.manifest().artifact_kind,
            created_at=artifact.manifest().created_at,
            runtime_state=runtime_state,
        )
        _invalidate_dashboard_cache(dash)
        _clear_runtime_caches(runtime_state)
        return ReportGenerationResponse(
            run_id=run_id,
            step_name=report_step.name,
            artifact_id=artifact.id,
            report=build_report_detail(artifact.manifest()),
        )

    def _step_details(bundle: _RunBundle, step_names: list[str]) -> list[StepDetail]:
        detail = _detail_for(bundle)
        manifest_by_step = _resolve_manifests_for_steps(dash, bundle.run.run_id, bundle.step_records, bundle=bundle, runtime_state=runtime_state)
        report_artifact_by_step = _report_artifact_ids_by_step(detail)
        any_report = _any_report_artifact_id(detail)
        report_manifests: dict[str, Any] = {}

        def report_manifest_for(step_name: str) -> Any | None:
            # The same report artifact the result endpoint reads.
            artifact_id = report_artifact_by_step.get(step_name) or any_report
            if artifact_id is None:
                return None
            if artifact_id not in report_manifests:
                report_manifests[artifact_id] = bundle.read_catalog.load_artifact(artifact_id)
            return report_manifests[artifact_id]

        return [
            build_step_detail_from_run_detail(
                run=bundle.run,
                run_detail=detail,
                target_step=name,
                artifact_manifest=manifest_by_step.get(name),
                report_artifact_id=report_artifact_by_step.get(name),
                report_manifest=report_manifest_for(name),
            )
            for name in step_names
        ]

    @app.get("/api/runs/{run_id}/steps/{step_name}", response_model=StepDetail)
    def get_step(run_id: str, step_name: str) -> StepDetail:
        bundle = _load_run_bundle(runtime_state, dash, run_id)
        try:
            return _step_details(bundle, [step_name])[0]
        except LookupError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/runs/{run_id}/steps-detail", response_model=StepDetailList)
    def bulk_step_detail(run_id: str) -> StepDetailList:
        """Return step detail for every step in the run in one response.

        Artifact manifests are resolved once per run (direct file reads by
        artifact id, one indexed scan for the rest) and kept on the cached
        bundle.
        """
        bundle = _load_run_bundle(runtime_state, dash, run_id)
        names = [step.step_name for step in bundle.run_detail.steps]
        return StepDetailList(step_details=_step_details(bundle, names))

    @app.post("/api/cache/invalidate")
    def cache_invalidate() -> dict[str, Any]:
        result: dict[str, Any] = {"ok": True}
        invalidator = getattr(dash.composite, "invalidate_all", None)
        if callable(invalidator):
            invalidator()
            result["catalog_cache"] = "cleared"
        else:
            result["catalog_cache"] = "not cached"
        clear_resolved_dataset_cache()
        clear_tokenizer_cache()
        _clear_runtime_caches(runtime_state)
        result["resolved_datasets"] = "cleared"
        result["tokenizers"] = "cleared"
        result["runs_response_cache"] = "cleared"
        result["run_bundle_cache"] = "cleared"
        return result

    @app.get("/api/cache/stats")
    def cache_stats() -> dict[str, Any]:
        out: dict[str, Any] = {"ok": True}
        stats_fn = getattr(dash.composite, "stats", None)
        if callable(stats_fn):
            out["catalog_cache"] = stats_fn()
        else:
            out["catalog_cache"] = None
        with runtime_state.run_bundle_lock:
            building = len(runtime_state.run_bundle_building)
        out["runtime"] = {
            "runs_cache_entries": runtime_state.runs_cache.live_entries(),
            "run_bundle_cache_entries": runtime_state.run_bundle_cache.live_entries(),
            "run_core_cache_entries": runtime_state.run_core_cache.live_entries(),
            "live_cache_entries": runtime_state.live_cache.live_entries(),
            "run_bundle_building": building,
        }
        if reader is not None:
            out["artifact_index"] = reader.artifacts.stats()
        if dash.pg is not None:
            out["pg"] = dash.pg.stats()
        return out

    @app.get(
        "/api/runs/{run_id}/steps/{step_name}/dataset-preview",
        response_model=DatasetPreview,
    )
    def dataset_preview(
        run_id: str,
        step_name: str,
        sample_size: int = Query(default=DEFAULT_SAMPLE_SIZE, ge=1, le=500),
        source_step: str | None = Query(default=None),
    ) -> DatasetPreview:
        bundle = _load_run_bundle(runtime_state, dash, run_id)
        run = _run_with_dataset_examples(runtime_state, dash, bundle, step_name, source_step)
        artifact_manifests_by_step = _resolve_manifests_for_steps(dash, run_id, bundle.step_records, bundle=bundle, runtime_state=runtime_state)
        return build_dataset_preview(
            run=run,
            target_step=step_name,
            sample_size=sample_size,
            source_step=source_step,
            artifact_manifests_by_step=artifact_manifests_by_step,
            local_cache_root=dash.local_root,
        )

    @app.get(
        "/api/runs/{run_id}/steps/{step_name}/label-preview",
        response_model=LabelPreview,
    )
    def label_preview(
        run_id: str,
        step_name: str,
        source_step: str | None = Query(default=None),
        sample_size: int = Query(default=DEFAULT_SAMPLE_SIZE, ge=1, le=500),
    ) -> LabelPreview:
        bundle = _load_run_bundle(runtime_state, dash, run_id)
        run = _run_with_dataset_examples(runtime_state, dash, bundle, step_name, source_step)
        artifact_manifests_by_step = _resolve_manifests_for_steps(dash, run_id, bundle.step_records, bundle=bundle, runtime_state=runtime_state)
        return build_label_preview(
            run=run,
            target_step=step_name,
            source_step=source_step,
            sample_size=sample_size,
            artifact_manifests_by_step=artifact_manifests_by_step,
            local_cache_root=dash.local_root,
        )

    @app.get("/api/reports/{artifact_id}", response_model=ReportDetail)
    def report_detail(artifact_id: str) -> ReportDetail:
        manifest = runtime_state.read_catalog.load_artifact(artifact_id)
        if manifest is None:
            raise HTTPException(status_code=404, detail=f"Unknown artifact_id: {artifact_id}")
        try:
            return build_report_detail(manifest)
        except ReportUnavailable as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.get("/api/reports/{artifact_id}/assets/{asset_path:path}")
    def report_asset(artifact_id: str, asset_path: str):
        from fastapi.responses import FileResponse

        manifest = runtime_state.read_catalog.load_artifact(artifact_id)
        if manifest is None:
            raise HTTPException(status_code=404, detail=f"Unknown artifact_id: {artifact_id}")
        try:
            root = resolve_report_root(manifest)
            file_path = safe_asset_path(root, asset_path)
        except ReportUnavailable as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        return FileResponse(file_path)

    @app.get(
        "/api/runs/{run_id}/steps/{step_name}/result",
        response_model=ResultPreview,
    )
    def step_result(run_id: str, step_name: str) -> ResultPreview:
        bundle = _load_run_bundle(runtime_state, dash, run_id)
        if not any(step.step_name == step_name for step in bundle.run_detail.steps):
            raise HTTPException(status_code=404, detail=f"Unknown step: {step_name}")
        artifact = _resolve_manifests_for_steps(dash, run_id, bundle.step_records, bundle=bundle, runtime_state=runtime_state).get(step_name)
        # Find a report artifact that might have a copied result for this step.
        # _report_artifact_ids_by_step walks resolved_depends_on, which can be
        # incomplete when WorkflowSpec.from_dict fails for remote-run specs.
        # Fall back to any report artifact from the run — the report runner
        # copies ALL input step results, not just direct deps.
        report_aid = _report_artifact_ids_by_step(bundle.run_detail).get(step_name)
        if report_aid is None:
            report_aid = _any_report_artifact_id(bundle.run_detail)
        report_manifest = bundle.read_catalog.load_artifact(report_aid) if report_aid else None
        return read_result_payload(
            artifact_manifest=artifact,
            report_manifest=report_manifest,
            step_name=step_name,
        )

    @app.get(
        "/api/runs/{run_id}/steps/{step_name}/prompt-preview",
        response_model=PromptPreview,
    )
    def prompt_preview(
        run_id: str,
        step_name: str,
        max_examples: int = Query(default=3, ge=1, le=10),
    ) -> PromptPreview:
        bundle = _load_run_bundle(runtime_state, dash, run_id)
        run = _run_with_dataset_examples(runtime_state, dash, bundle, step_name, None)
        return build_prompt_preview(run=run, target_step=step_name, max_examples=max_examples)

    from pipelines_v2.dashboard.live_api import register_live_routes

    register_live_routes(app)

    resolved_static_dir = Path(static_dir) if static_dir is not None else workspace_config.dashboard_static_dir()
    if resolved_static_dir is not None:
        _mount_static(app, Path(resolved_static_dir))

    return app


def _short(exc: BaseException, limit: int = 200) -> str:
    text = " ".join(str(exc).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _optional_str(value: Any) -> str | None:
    return None if value is None else str(value)


def _same_origin(origin: str, request: Any) -> bool:
    """True when `origin` is the origin the request was sent to."""
    host = request.headers.get("host")
    if not host:
        return False
    return origin.lower() in {f"http://{host}".lower(), f"https://{host}".lower()}


# ---------------------------------------------------------------------------
# Sources
# ---------------------------------------------------------------------------


def _catalog_leaves(catalog: Any) -> list[Any] | None:
    """Return the storage catalogs a wrapper reads, or None when unknown."""
    if isinstance(catalog, CachedCatalog):
        return _catalog_leaves(catalog.inner)
    if isinstance(catalog, CompositeCatalog):
        leaves: list[Any] = []
        for child in catalog.catalogs:
            sub = _catalog_leaves(child)
            if sub is None:
                return None
            leaves.extend(sub)
        return leaves
    if isinstance(catalog, (FileCatalog, PostgresCatalog, NullCatalog)):
        return [catalog]
    return None


def _covered_by_direct_sources(catalog: Any, dash: DashboardCatalog) -> bool:
    """True when the local reader and the pg pool already read all of `catalog`."""
    leaves = _catalog_leaves(catalog)
    if leaves is None:
        return False
    for leaf in leaves:
        if leaf is dash.local or isinstance(leaf, NullCatalog):
            continue
        if isinstance(leaf, FileCatalog) and _same_path(leaf.root, dash.local_root):
            continue
        if isinstance(leaf, PostgresCatalog) and dash.pg is not None:
            continue
        return False
    return True


def _same_path(left: Any, right: Any) -> bool:
    try:
        return Path(str(left)).resolve() == Path(str(right)).resolve()
    except OSError:
        return False


def _attach_readers(runtime_state: _DashboardAppState, dash: DashboardCatalog) -> None:
    """Create the read-only local reader and the read catalog for one app."""
    if runtime_state.reader is None and dash.local_root is not None:
        index = getattr(dash.composite, "artifact_index", None)
        if index is not None and not _same_path(getattr(index, "root", ""), dash.local_root):
            index = None
        runtime_state.reader = LocalCatalogReader(Path(dash.local_root), artifact_index=index)
    if runtime_state.pg is None and dash.pg is not None:
        runtime_state.pg = _PgGuard(dash.pg)
    if runtime_state.read_catalog is None:
        runtime_state.read_catalog = _dashboard_read_catalog(
            dash, reader=runtime_state.reader, pg=runtime_state.pg
        )


def _dashboard_read_catalog(
    dash: DashboardCatalog,
    *,
    reader: LocalCatalogReader | None = None,
    pg: Any = None,
) -> _DashboardReadCatalog:
    """Build the ordered read view: local reader, pg pool, then fallbacks.

    The composite and raw catalogs wrap `FileCatalog`, which creates
    directories when it reads. They are listed only when they can reach
    something the local reader and the pg pool cannot.
    """
    sources: list[_CatalogSource] = []
    if reader is None and dash.local_root is not None:
        reader = LocalCatalogReader(Path(dash.local_root))
    if reader is not None:
        sources.append(_CatalogSource(name="local", catalog=reader))
    if dash.pg is not None:
        sources.append(_CatalogSource(name="pg", catalog=pg if pg is not None else dash.pg))
    seen: set[int] = set()
    seen_leaves: list[set[int]] = []
    for name, candidate in (("composite", dash.composite), ("raw", dash.raw)):
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        if _covered_by_direct_sources(candidate, dash):
            continue
        leaves = _catalog_leaves(candidate)
        if leaves is not None:
            leaf_ids = {id(leaf) for leaf in leaves}
            if leaf_ids in seen_leaves:
                continue
            seen_leaves.append(leaf_ids)
        sources.append(_CatalogSource(name=name, catalog=candidate))
    return _DashboardReadCatalog(tuple(sources))


# ---------------------------------------------------------------------------
# Run list
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _PgListPart:
    """Everything /api/runs reads from Postgres for one filter set."""

    rows: list[dict[str, Any]]
    counts: dict[str, dict[str, int]]
    report_local: dict[str, bool]
    last_activity: dict[str, str]
    all_run_ids: list[str] | None
    warnings: list[str] = field(default_factory=list)
    fresh: bool = True


def _load_pg_list_part(
    pg: Any,
    *,
    workflow_name: str | None,
    status: str | None,
    limit: int | None,
) -> _PgListPart:
    """Read the Postgres part of the run list. Raises when the list query fails."""
    rows = pg.list_workflow_runs_light(workflow_name=workflow_name, status=status, limit=limit)
    warnings: list[str] = []
    run_ids = [row["run_id"] for row in rows]
    try:
        counts = pg.step_status_counts(run_ids) if run_ids else {}
    except Exception as exc:
        counts = {}
        warnings.append(f"Step counts could not be read from Postgres ({type(exc).__name__}).")
    # Batch-check report local availability so the frontend doesn't need N
    # per-run /report-status calls.
    report_local: dict[str, bool] = {}
    report_runs = [row["run_id"] for row in rows if row.get("has_report")]
    if report_runs:
        try:
            report_aids = pg.report_artifact_ids_for_runs(report_runs)
            manifests = pg.batch_load_artifacts(list(report_aids.values())) if report_aids else {}
            for run_id, artifact_id in report_aids.items():
                report_local[run_id] = report_is_local(manifests.get(artifact_id))
        except Exception:
            report_local = {}
    # Newest step timestamp of the runs that still read `running`: the
    # liveness fallback for a run that has no local progress files.
    last_activity: dict[str, str] = {}
    running = [row["run_id"] for row in rows if str(row.get("status") or "").lower() == "running"]
    activity_fn = getattr(pg, "step_last_activity", None)
    if running and callable(activity_fn):
        try:
            last_activity = dict(activity_fn(running))
        except Exception:
            last_activity = {}
    all_run_ids: list[str] | None = None
    ids_fn = getattr(pg, "list_workflow_run_ids", None)
    if callable(ids_fn):
        try:
            all_run_ids = list(ids_fn(workflow_name=workflow_name, status=status))
        except Exception:
            all_run_ids = None
    return _PgListPart(
        rows=rows,
        counts=counts,
        report_local=report_local,
        last_activity=last_activity,
        all_run_ids=all_run_ids,
        warnings=warnings,
    )


def _local_summary_rows(
    reader: LocalCatalogReader | None,
    *,
    workflow_name: str | None,
    status: str | None,
) -> list[dict[str, Any]]:
    """Return the local summary rows that match the filters, unsorted.

    Reads the summary sidecars only. It never parses a full run record for a
    run that has a sidecar, and it keeps no full record in memory.
    """
    if reader is None:
        return []
    rows = reader.list_run_summaries()
    if workflow_name is not None:
        rows = [row for row in rows if row.get("workflow_name") == workflow_name]
    if status is not None:
        rows = [row for row in rows if row.get("status") == status]
    return rows


def _parallel_local_summaries(
    local_catalog: Any,
    *,
    seen: set[str],
    workflow_name: str | None,
    status: str | None,
    limit: int | None,
) -> list[Any]:
    """Return lightweight local run summaries, newest first.

    `local_catalog` is a `LocalCatalogReader` or any catalog with a `root`.
    The read has no side effects.
    """
    reader = (
        local_catalog
        if isinstance(local_catalog, LocalCatalogReader)
        else LocalCatalogReader(Path(str(local_catalog.root)))
    )
    rows = _local_summary_rows(reader, workflow_name=workflow_name, status=status)
    results = [_summary_from_local_light(row) for row in rows if row.get("run_id") not in seen]
    results.sort(key=lambda summary: (summary.started_at, summary.run_id), reverse=True)
    if limit is not None:
        return results[:limit]
    return results


def _summary_from_local_light(row: dict[str, Any]):
    counts = {
        str(status_name): int(count)
        for status_name, count in dict(row.get("step_counts") or {}).items()
    }
    return _summary_from_light(
        row,
        counts,
        report_local=row.get("report_local"),
        declared_total=int(row.get("step_total") or 0),
    )


def _summary_from_light(
    row: dict[str, Any],
    status_counts: dict[str, int],
    *,
    report_local: bool | None = None,
    declared_total: int | None = None,
):
    """Build a RunSummary from a lightweight list row plus aggregated step
    status counts. Avoids ever loading the run's workflow_payload.

    `declared_total` is the number of steps the workflow declares. Without
    it the row's own `step_total` is used.
    """
    if declared_total is None and row.get("step_total"):
        declared_total = int(row["step_total"])
    return RunSummary(
        run_id=row["run_id"],
        workflow_name=row["workflow_name"],
        workflow_hash=row["workflow_hash"],
        workflow_spec_hash=row["workflow_spec_hash"],
        status=row["status"],
        started_at=row["started_at"],
        finished_at=row["finished_at"],
        parent_run_id=row["parent_run_id"],
        error=row["error"],
        step_counts=step_counts_from_histogram(status_counts, declared_total=declared_total),
        has_report=bool(row["has_report"]),
        report_local=report_local,
    )


def _row_liveness(
    summary: RunSummary,
    *,
    reader: LocalCatalogReader | None,
    extra_timestamps: tuple[Any, ...] = (),
    now: datetime,
    stale_after_seconds: float,
) -> RunLiveness:
    """Derive the liveness of one list row.

    Progress files and step records are read only for a run that still reads
    `running`. A finished run uses `finished_at`.
    """
    progress: RunProgress | None = None
    timestamps: list[Any] = list(extra_timestamps)
    if str(summary.status or "").lower() == "running" and reader is not None:
        progress = reader.read_progress(summary.run_id)
        if progress.newest_created_at is None:
            timestamps.extend(step_record_timestamps(reader.list_workflow_steps(summary.run_id)))
    return derive_run_liveness(
        status=summary.status,
        started_at=summary.started_at,
        finished_at=summary.finished_at,
        progress=progress,
        step_timestamps=timestamps,
        now=now,
        stale_after_seconds=stale_after_seconds,
    )


def _local_report_available(
    runtime_state: _DashboardAppState,
    reader: LocalCatalogReader | None,
    run_id: str,
) -> bool:
    """True when the report of a local run can be opened now.

    Finds the report step record by reading the step files whose name
    mentions a report first. The answer is cached per step-directory
    version.
    """
    if reader is None:
        return False
    signature = reader.steps_signature(run_id)
    key = (run_id, signature)
    cached = runtime_state.report_local_cache.get(key)
    if cached is not _MISS:
        return bool(cached)
    available = False
    steps_dir = reader.steps_dir(run_id)
    try:
        names = [name for name in os.listdir(steps_dir) if name.endswith(".json")]
    except OSError:
        names = []
    names.sort(key=lambda name: ("report" not in name.lower(), name))
    for name in names:
        try:
            with (steps_dir / name).open("r", encoding="utf-8") as handle:
                record = json.load(handle)
        except (OSError, ValueError):
            continue
        if not isinstance(record, dict) or record.get("artifact_kind") != "report" or not record.get("artifact_id"):
            continue
        available = report_is_local(reader.load_artifact(str(record["artifact_id"])))
        break
    runtime_state.report_local_cache.put(key, available, _REPORT_LOCAL_TTL)
    return available


# ---------------------------------------------------------------------------
# Run bundles
# ---------------------------------------------------------------------------


def _strip_info(stats: StripStats) -> PayloadStripInfo | None:
    payload = stats.to_dict()
    return PayloadStripInfo(**payload) if payload is not None else None


def _core_from_full_record(run: Any, *, origin: str) -> _RunCore:
    """Strip a run record loaded with its full payload."""
    payload = run.workflow_payload if isinstance(run.workflow_payload, Mapping) else {}
    stripped, _stats = strip_payload_examples(payload)
    record = dataclasses.replace(run, workflow_payload=stripped) if dataclasses.is_dataclass(run) else run
    return _RunCore(
        run=record,
        skeleton=build_run_skeleton(record),
        strip=_strip_info(stats_from_payload(stripped)),
        origin=origin,
    )


def _load_run_core(
    runtime_state: _DashboardAppState,
    dash: DashboardCatalog,
    run_id: str,
) -> _RunCore | None:
    """Load the stripped run record and its payload-derived skeleton.

    A local run is cached per run-file version, so a run whose steps change
    does not re-read its (possibly huge) run file. A remote run keeps the
    stripped payload for a few minutes and refreshes only the run header.
    No full run record is kept.
    """
    _attach_readers(runtime_state, dash)
    reader = runtime_state.reader
    file_signature = reader.run_file_signature(run_id) if reader is not None else None
    cached = runtime_state.run_core_cache.get(run_id)
    if cached is not _MISS and cached.file_signature == file_signature:
        if file_signature is not None:
            return cached
        refreshed = _refresh_remote_header(runtime_state.pg, cached)
        if refreshed is not None:
            return refreshed

    def build() -> _RunCore | None:
        if file_signature is not None and reader is not None:
            loaded = reader.load_workflow_run_stripped(run_id)
            if loaded is not None:
                run, stats = loaded
                core = _RunCore(
                    run=run,
                    skeleton=build_run_skeleton(run),
                    strip=_strip_info(stats),
                    origin="local",
                    file_signature=file_signature,
                )
                ttl = _RACY_TTL if is_racy_mtime(file_signature[0]) else _LOCAL_BUNDLE_TTL
                runtime_state.run_core_cache.put(run_id, core, ttl)
                return core
        core = None
        pg = runtime_state.pg
        if pg is not None:
            # Pooled Postgres with stripped payload (no top-level examples).
            loader = getattr(pg, "load_workflow_run_light", None) or getattr(pg, "load_workflow_run", None)
            if callable(loader):
                try:
                    run = loader(run_id)
                except Exception:
                    run = None
                if run is not None:
                    core = _core_from_full_record(run, origin="pg")
        if core is None:
            for source in runtime_state.read_catalog.fallback_sources():
                loader = getattr(source.catalog, "load_workflow_run", None)
                if not callable(loader):
                    continue
                try:
                    run = loader(run_id)
                except Exception:
                    continue
                if run is not None:
                    core = _core_from_full_record(run, origin=source.name)
                    break
        if core is not None:
            runtime_state.run_core_cache.put(run_id, core, _REMOTE_CORE_TTL)
        return core

    return runtime_state.core_flight.do((run_id, file_signature), build)


def _refresh_remote_header(pg: Any, core: _RunCore) -> _RunCore | None:
    """Return `core` with the current status fields of a Postgres run.

    Returns None when the header cannot be read cheaply. The caller then
    reloads the run.
    """
    if core.origin != "pg" or pg is None:
        return None
    header_fn = getattr(pg, "load_workflow_run_header", None)
    if not callable(header_fn):
        return None
    try:
        header = header_fn(core.run.run_id)
    except Exception:
        return None
    if header is None or header.get("workflow_hash") != core.run.workflow_hash:
        return None
    run = dataclasses.replace(
        core.run,
        status=header["status"],
        started_at=header["started_at"],
        finished_at=header["finished_at"],
        error=header["error"],
    )
    return dataclasses.replace(core, run=run)


def _bundle_signature(
    runtime_state: _DashboardAppState,
    run_id: str,
) -> tuple[Any, ...] | None:
    reader = runtime_state.reader
    if reader is None:
        return None
    file_signature = reader.run_file_signature(run_id)
    if file_signature is None:
        return None
    return (file_signature, reader.steps_signature(run_id))


def _cached_bundle(runtime_state: _DashboardAppState, run_id: str) -> _RunBundle | None:
    """Return the cached bundle when the files it was built from are unchanged."""
    cached = runtime_state.run_bundle_cache.get(run_id)
    if cached is _MISS:
        return None
    if cached.signature != _bundle_signature(runtime_state, run_id):
        return None
    return cached


def _load_run_bundle(
    runtime_state: _DashboardAppState,
    dash: DashboardCatalog,
    run_id: str,
) -> _RunBundle:
    """Load or cache a run bundle. Collapses concurrent requests for the same
    run_id so only one thread builds the bundle; the rest wait on an Event.

    A bundle of a local run stays valid while the run file and the run's
    step directory keep their mtime, so a resumed run is picked up on the
    next request. A bundle with a remote source expires after a few seconds.
    """
    import logging as _log

    from fastapi import HTTPException

    _p = _log.getLogger("pipelines_v2.dashboard.perf")
    _attach_readers(runtime_state, dash)

    cached = _cached_bundle(runtime_state, run_id)
    if cached is not None:
        return cached

    # Slow path: serialize cache-fill per run_id.
    build_event: threading.Event | None = None
    builder = False
    with runtime_state.run_bundle_lock:
        # Check if another thread is already building this run_id.
        build_event = runtime_state.run_bundle_building.get(run_id)
        if build_event is None:
            build_event = threading.Event()
            runtime_state.run_bundle_building[run_id] = build_event
            builder = True

    if not builder and build_event is not None:
        # Another thread is building — wait for it (up to 30s).
        build_event.wait(timeout=30.0)
        cached = _cached_bundle(runtime_state, run_id)
        if cached is not None:
            return cached
        # If still not cached, fall through and build ourselves.
    try:
        read_catalog = runtime_state.read_catalog
        t0 = time_mod.perf_counter()
        # Signature first: a write that lands during the build then makes the
        # cached bundle invalid instead of hiding behind a newer signature.
        signature = _bundle_signature(runtime_state, run_id)
        core = _load_run_core(runtime_state, dash, run_id)
        t1 = time_mod.perf_counter()
        if core is None:
            raise HTTPException(status_code=404, detail=f"Unknown run_id: {run_id}")
        run = core.run
        step_records = read_catalog.list_workflow_steps(run_id)
        t2 = time_mod.perf_counter()
        detail = build_run_detail(
            run,
            step_records,
            skeleton=core.skeleton,
            payload_stripped=core.strip,
        )
        t3 = time_mod.perf_counter()

        _p.info(
            "load_run_bundle(%s): load_run=%.0fms list_steps=%.0fms build_detail=%.0fms total=%.0fms",
            run_id,
            (t1 - t0) * 1000,
            (t2 - t1) * 1000,
            (t3 - t2) * 1000,
            (t3 - t0) * 1000,
        )
        bundle = _RunBundle(
            run=run,
            step_records=step_records,
            run_detail=detail,
            read_catalog=read_catalog,
            origin=core.origin,
            signature=signature,
            skeleton=core.skeleton,
            strip=core.strip,
        )
        terminal = str(run.status or "").lower() in TERMINAL_RUN_STATUSES
        local_only = signature is not None and len(read_catalog.sources) == 1
        if local_only:
            racy = is_racy_mtime(max(signature[0][0], signature[1]))
            ttl = _RACY_TTL if racy else _LOCAL_BUNDLE_TTL
        else:
            ttl = _REMOTE_TERMINAL_TTL if terminal else _REMOTE_ACTIVE_TTL
        runtime_state.run_bundle_cache.put(run_id, bundle, ttl)
        return bundle
    finally:
        if builder and build_event is not None:
            with runtime_state.run_bundle_lock:
                active = runtime_state.run_bundle_building.get(run_id)
                if active is build_event:
                    runtime_state.run_bundle_building.pop(run_id, None)
                    build_event.set()


def _clear_runtime_caches(runtime_state: _DashboardAppState) -> None:
    runtime_state.runs_cache.clear()
    runtime_state.pg_list_cache.clear()
    runtime_state.run_bundle_cache.clear()
    runtime_state.run_core_cache.clear()
    runtime_state.live_cache.clear()
    runtime_state.report_local_cache.clear()
    if runtime_state.reader is not None:
        runtime_state.reader.clear()


def _load_full_run(
    runtime_state: _DashboardAppState,
    dash: DashboardCatalog,
    run_id: str,
) -> Any | None:
    """Load a run record with its complete payload. The result is not cached."""
    _attach_readers(runtime_state, dash)
    return runtime_state.read_catalog.load_workflow_run(run_id)


def _run_with_dataset_examples(
    runtime_state: _DashboardAppState,
    dash: DashboardCatalog,
    bundle: _RunBundle,
    target_step: str,
    source_step: str | None,
) -> Any:
    """Return a run record that holds the examples a preview of `target_step` reads.

    The bundle keeps a stripped payload. When the dataset the preview needs
    was stripped, the run is read again with the examples of that one step
    kept. The result is used for one response and then dropped.
    """
    run = bundle.run
    if bundle.strip is None:
        return run
    origin = dataset_origin_step_name(run, target_step, source_step)
    if origin is None:
        return run
    steps = run.workflow_payload.get("steps", ()) if isinstance(run.workflow_payload, Mapping) else ()
    origin_payload = next(
        (step for step in steps if isinstance(step, Mapping) and step.get("name") == origin),
        None,
    )
    if not step_has_stripped_examples(origin_payload):
        return run
    reader = runtime_state.reader
    if bundle.origin == "local" and reader is not None:
        loaded = reader.load_workflow_run_stripped(run.run_id, keep_steps={origin})
        if loaded is not None:
            return loaded[0]
    full = _load_full_run(runtime_state, dash, run.run_id)
    if full is None:
        return run
    payload = full.workflow_payload if isinstance(full.workflow_payload, Mapping) else {}
    kept, _stats = strip_payload_examples(payload, keep_steps={origin})
    return dataclasses.replace(full, workflow_payload=kept)


def _build_run_report_status(catalog: Any, run_detail: RunDetail) -> RunReportStatus:
    report_step = next((step for step in run_detail.steps if step.spec_kind == "report"), None)
    if report_step is None:
        report_step = next((step for step in run_detail.steps if step.artifact_kind == "report"), None)
    if report_step is None:
        return RunReportStatus()
    artifact_id = report_step.artifact_id
    if not artifact_id:
        return RunReportStatus(
            has_report_step=True,
            step_name=report_step.step_name,
            artifact_id=None,
            local_available=False,
            reason="No report artifact is currently recorded for this run.",
        )
    manifest = catalog.load_artifact(artifact_id)
    if manifest is None:
        return RunReportStatus(
            has_report_step=True,
            step_name=report_step.step_name,
            artifact_id=artifact_id,
            local_available=False,
            reason=f"Report artifact manifest is unavailable for {artifact_id}.",
        )
    try:
        resolve_report_root(manifest)
    except ReportUnavailable as exc:
        return RunReportStatus(
            has_report_step=True,
            step_name=report_step.step_name,
            artifact_id=artifact_id,
            local_available=False,
            reason=str(exc),
        )
    return RunReportStatus(
        has_report_step=True,
        step_name=report_step.step_name,
        artifact_id=artifact_id,
        local_available=True,
        reason=None,
    )


def _workflow_step_context(
    *,
    run: Any,
    workflow: WorkflowSpec,
    report_step: WorkflowStep,
    existing_record: WorkflowStepRecord | None,
) -> WorkflowStepContext:
    ordered = workflow.ordered_steps()
    step_index = next((index for index, step in enumerate(ordered) if step.name == report_step.name), 0)
    return WorkflowStepContext(
        run_id=run.run_id,
        workflow_name=run.workflow_name,
        workflow_hash=run.workflow_hash,
        workflow_spec_hash=run.workflow_spec_hash,
        step_name=report_step.name,
        step_index=existing_record.step_index if existing_record is not None else step_index,
        runner=existing_record.runner if existing_record is not None else report_step.runner,
        step_semantic_hash=existing_record.step_semantic_hash if existing_record is not None else report_step.semantic_hash(),
        step_spec_hash=existing_record.step_spec_hash if existing_record is not None else report_step.spec_hash(),
    )


def _step_record_by_name(step_records: list[WorkflowStepRecord]) -> dict[str, WorkflowStepRecord]:
    return {record.step_name: record for record in step_records}


def _mirror_generated_report_to_local_catalog(
    *,
    dash: DashboardCatalog,
    bundle: _RunBundle,
    report_step: WorkflowStep,
    artifact_id: str,
    artifact_kind: str,
    created_at: str,
    runtime_state: _DashboardAppState | None = None,
) -> None:
    # The bundle holds a stripped payload, which must never replace a run
    # record. A run that is already in the local catalog keeps its file; a
    # run from another source is mirrored with its complete payload.
    reader = runtime_state.reader if runtime_state is not None else None
    already_local = reader is not None and reader.has_run(bundle.run.run_id)
    if not already_local:
        full_run = None
        if runtime_state is not None:
            full_run = _load_full_run(runtime_state, dash, bundle.run.run_id)
        if full_run is None and bundle.strip is None:
            full_run = bundle.run
        if full_run is not None:
            dash.local.record_workflow_run(full_run)
    records_by_name = _step_record_by_name(bundle.step_records)
    target = records_by_name.get(report_step.name)
    for record in bundle.step_records:
        if record.step_name != report_step.name:
            dash.local.record_workflow_step(record)
            continue
        dash.local.record_workflow_step(
            dataclasses.replace(
                record,
                status="completed",
                artifact_id=artifact_id,
                artifact_kind=artifact_kind,
                started_at=created_at,
                finished_at=created_at,
                runtime_app_id=None,
                reused_from_run_id=None,
                reused_from_artifact_id=None,
            )
        )
    if target is None:
        context = _workflow_step_context(
            run=bundle.run,
            workflow=WorkflowSpec.from_dict(dict(bundle.run.workflow_payload)),
            report_step=report_step,
            existing_record=None,
        )
        dash.local.record_workflow_step(
            WorkflowStepRecord(
                run_id=context.run_id,
                workflow_hash=context.workflow_hash,
                workflow_step_key=context.workflow_step_key,
                step_name=context.step_name,
                step_index=context.step_index,
                runner=context.runner,
                status="completed",
                step_semantic_hash=context.step_semantic_hash,
                step_spec_hash=context.step_spec_hash,
                artifact_id=artifact_id,
                artifact_kind=artifact_kind,
                started_at=created_at,
                finished_at=created_at,
            )
        )


def _invalidate_dashboard_cache(dash: DashboardCatalog) -> None:
    invalidator = getattr(dash.composite, "invalidate_all", None)
    if callable(invalidator):
        invalidator()


def _resolve_manifests_for_steps(
    dash: DashboardCatalog,
    run_id: str,
    step_records: list[Any],
    *,
    bundle: _RunBundle | None = None,
    runtime_state: _DashboardAppState | None = None,
) -> dict[str, Any]:
    """Resolve step_name -> artifact manifest for the recorded steps of a run.

    The result is kept on the run bundle, so a run page resolves its
    manifests once. Concurrent requests for one bundle share the work.
    """
    if bundle is None:
        return _resolve_manifests(dash, run_id, step_records, runtime_state=runtime_state)
    if bundle.manifests is not None:
        return bundle.manifests
    with bundle.manifest_lock:
        if bundle.manifests is None:
            bundle.manifests = _resolve_manifests(dash, run_id, step_records, runtime_state=runtime_state)
        return bundle.manifests


def _resolve_manifests(
    dash: DashboardCatalog,
    run_id: str,
    step_records: list[Any],
    *,
    runtime_state: _DashboardAppState | None,
) -> dict[str, Any]:
    reader = runtime_state.reader if runtime_state is not None else None
    if reader is None and dash.local_root is not None:
        reader = LocalCatalogReader(Path(dash.local_root))
    fallbacks = (
        runtime_state.read_catalog.fallback_sources()
        if runtime_state is not None and runtime_state.read_catalog is not None
        else _dashboard_read_catalog(dash, reader=reader).fallback_sources()
    )
    manifest_by_step: dict[str, Any] = {}

    # 1. The step record names its artifact: one direct file read each.
    if reader is not None:
        for record in step_records:
            if record.artifact_id:
                manifest = reader.load_artifact(record.artifact_id)
                if manifest is not None:
                    manifest_by_step[record.step_name] = manifest

    # 2. Artifacts that are not in the local catalog: one batched query.
    pg_by_key: dict[str, Any] = {}
    pg = runtime_state.pg if runtime_state is not None and runtime_state.pg is not None else dash.pg
    if pg is not None:
        try:
            wanted = [
                record.artifact_id
                for record in step_records
                if record.artifact_id and record.step_name not in manifest_by_step
            ]
            if wanted:
                by_aid = pg.batch_load_artifacts(wanted)
                for record in step_records:
                    if record.step_name not in manifest_by_step and record.artifact_id in by_aid:
                        manifest_by_step[record.step_name] = by_aid[record.artifact_id]
            if any(record.step_name not in manifest_by_step for record in step_records):
                pg_by_key = dict(pg.find_artifacts_for_run(run_id))
        except Exception:
            pg_by_key = {}

    # 3. Steps whose record names no artifact: look the manifest up by its
    #    workflow context. The local side is one indexed catalog scan, shared
    #    by every step, run, and concurrent request.
    remaining = [record for record in step_records if record.step_name not in manifest_by_step]
    if remaining:
        local_by_key = reader.artifacts.artifact_ids_for_run(run_id) if reader is not None else {}
        for record in remaining:
            candidates: list[tuple[tuple[str, int], Any]] = []
            local_id = local_by_key.get(record.workflow_step_key)
            if local_id is not None and reader is not None:
                manifest = reader.load_artifact(local_id)
                if manifest is not None:
                    candidates.append((_artifact_source_sort_key(manifest, "local"), manifest))
            manifest = pg_by_key.get(record.workflow_step_key)
            if manifest is not None:
                candidates.append((_artifact_source_sort_key(manifest, "pg"), manifest))
            for source in fallbacks:
                manifest = _find_in_source(source.catalog, run_id, record)
                if manifest is not None:
                    candidates.append((_artifact_source_sort_key(manifest, source.name), manifest))
            if candidates:
                manifest_by_step[record.step_name] = max(candidates, key=lambda item: item[0])[1]
    return manifest_by_step


def _find_in_source(catalog: Any, run_id: str, record: Any) -> Any | None:
    manifest = None
    finder = getattr(catalog, "find_artifact_for_workflow_step", None)
    if callable(finder):
        try:
            manifest = finder(run_id=run_id, workflow_step_key=record.workflow_step_key)
        except Exception:
            manifest = None
    if manifest is None and record.artifact_id:
        loader = getattr(catalog, "load_artifact", None)
        if callable(loader):
            try:
                manifest = loader(record.artifact_id)
            except Exception:
                manifest = None
    return manifest


def _prewarm_run_bundles(
    runtime_state: _DashboardAppState,
    dash: DashboardCatalog,
    run_ids: list[str],
) -> None:
    """Background pre-warm: fetch and cache the top N run bundles so they're
    instant when the user clicks from the /runs index. Skips runs that are
    already cached. Uses a daemon thread to avoid blocking the response."""
    uncached = [rid for rid in run_ids if _cached_bundle(runtime_state, rid) is None]
    if not uncached:
        return

    import logging as _log
    _p = _log.getLogger("pipelines_v2.dashboard.perf")

    def _warm():
        for rid in uncached:
            try:
                _load_run_bundle(runtime_state, dash, rid)
                _p.debug("prewarm: cached %s", rid)
            except Exception:
                pass  # non-critical

    t = threading.Thread(target=_warm, daemon=True, name="prewarm-bundles")
    t.start()


def _any_report_artifact_id(run_detail: RunDetail) -> str | None:
    """Return the artifact_id of any completed report step in the run."""
    for step in run_detail.steps:
        if step.artifact_kind == "report" and step.artifact_id:
            return step.artifact_id
    return None


def _report_artifact_ids_by_step(run_detail: RunDetail) -> dict[str, str]:
    """Map each step to a downstream report artifact, if one exists.

    The first report step in workflow order wins for shared ancestors. This
    keeps the mapping stable and avoids repeatedly traversing the DAG.
    """
    by_name = {step.step_name: step for step in run_detail.steps}
    result: dict[str, str] = {}
    for step in run_detail.steps:
        if step.spec_kind != "report" or not step.artifact_id:
            continue
        stack = [step.step_name]
        visited: set[str] = set()
        while stack:
            current = stack.pop()
            if current in visited:
                continue
            visited.add(current)
            result.setdefault(current, step.artifact_id)
            current_step = by_name.get(current)
            if current_step is None:
                continue
            stack.extend(current_step.resolved_depends_on)
    return result


def _mount_static(app: "FastAPI", static_dir: Path) -> None:
    from starlette.exceptions import HTTPException as StarletteHTTPException
    from fastapi.staticfiles import StaticFiles

    class _SPAStaticFiles(StaticFiles):
        async def get_response(self, path: str, scope):  # type: ignore[override]
            method = scope.get("method", "GET")
            # The SPA fallback is for page routes. An unknown API path is an
            # error the client must see as JSON, not as the index page.
            normalized = path.replace("\\", "/").lstrip("/")
            if normalized == "api" or normalized.startswith("api/"):
                raise StarletteHTTPException(status_code=404, detail="Not Found")
            try:
                response = await super().get_response(path, scope)
            except StarletteHTTPException as exc:
                if exc.status_code != 404:
                    raise
                if method not in {"GET", "HEAD"}:
                    raise
                return await super().get_response("index.html", scope)
            if response.status_code == 404 and method in {"GET", "HEAD"}:
                return await super().get_response("index.html", scope)
            return response

    if not static_dir.exists():
        return
    app.mount("/", _SPAStaticFiles(directory=static_dir, html=True), name="dashboard")
