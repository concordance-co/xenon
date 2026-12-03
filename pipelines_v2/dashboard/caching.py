"""Dashboard-local caching for catalog reads.

`CachedCatalog` wraps a `CompositeCatalog` (or any catalog implementing the
subset of methods the dashboard reads) with a TTL-tiered in-memory cache so
repeat requests don't round-trip to Postgres. `ArtifactIndex` gives read-only,
indexed access to the artifact manifests of a local file catalog. Both live
entirely in `pipelines_v2.dashboard` — core `pipelines_v2.storage` code is
untouched.

Caching strategy
----------------
- `list_workflow_runs(...)` and `load_workflow_run(run_id)` → never cached.
  They return full run records, and a record embeds materialized datasets
  (hundreds of MB for some runs). The server keeps its own cache of stripped
  records instead.
- `list_workflow_steps(run_id)` → cached for a few seconds only. A resumed run
  changes its step records while the run status still reads terminal, so the
  run status is not a safe cache key.
- `load_artifact(artifact_id)` → cached for `cold_ttl` (artifact manifests
  are write-once).
- `find_artifact_for_workflow_step(...)` → hit cached for `cold_ttl`; miss
  cached briefly so we don't re-query Postgres every request for an in-flight
  step. Local lookups use `ArtifactIndex` (one scan per catalog) and are not
  cached here.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any, Callable

from pipelines_v2.storage.artifacts import ArtifactManifest
from pipelines_v2.workflow.records import WorkflowRunRecord, WorkflowStepRecord


# Upper bound for cached step lists. Step records change while a run is
# resumed, and a local read costs 1-3 ms, so a longer TTL only buys staleness.
STEP_LIST_TTL_CAP_SECONDS = 3.0

_MISS = object()  # sentinel distinct from None so cached-None is a real hit


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0
    invalidations: int = 0

    def to_dict(self) -> dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "invalidations": self.invalidations,
        }


@dataclass
class _TTLCache:
    """Small LRU with per-entry TTLs. Thread-safe, no external deps."""

    maxsize: int = 2048
    _data: "OrderedDict[Any, tuple[float, Any]]" = field(
        default_factory=OrderedDict, repr=False
    )
    _lock: Lock = field(default_factory=Lock, repr=False)
    stats: CacheStats = field(default_factory=CacheStats)

    def get(self, key: Any) -> Any:
        """Return the cached value, or the `_MISS` sentinel if absent/expired.

        Callers must check `value is _MISS` — the cached value may itself be
        `None` (used to remember a negative lookup).
        """
        now = time.monotonic()
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self.stats.misses += 1
                return _MISS
            expiry, value = entry
            if expiry < now:
                self._data.pop(key, None)
                self.stats.misses += 1
                return _MISS
            self._data.move_to_end(key)
            self.stats.hits += 1
            return value

    def put(self, key: Any, value: Any, ttl: float) -> None:
        with self._lock:
            self._data[key] = (time.monotonic() + ttl, value)
            self._data.move_to_end(key)
            while len(self._data) > self.maxsize:
                self._data.popitem(last=False)
                self.stats.evictions += 1

    def pop(self, key: Any) -> None:
        with self._lock:
            if self._data.pop(key, None) is not None:
                self.stats.invalidations += 1

    def clear(self) -> None:
        with self._lock:
            self.stats.invalidations += len(self._data)
            self._data.clear()

    def live_entries(self) -> int:
        """Return the number of entries that have not expired."""
        now = time.monotonic()
        with self._lock:
            return sum(1 for expiry, _value in self._data.values() if expiry >= now)

    def prune(self) -> None:
        """Drop expired entries."""
        now = time.monotonic()
        with self._lock:
            expired = [key for key, (expiry, _value) in self._data.items() if expiry < now]
            for key in expired:
                self._data.pop(key, None)


class SingleFlight:
    """Collapse concurrent calls for one key into a single execution.

    The first caller for a key runs `fn`. Callers that arrive while it runs
    wait and receive the same result (or the same exception).
    """

    def __init__(self) -> None:
        self._lock = Lock()
        self._calls: dict[Any, _Flight] = {}

    def do(self, key: Any, fn: Callable[[], Any]) -> Any:
        with self._lock:
            flight = self._calls.get(key)
            leader = flight is None
            if flight is None:
                flight = _Flight()
                self._calls[key] = flight
        if not leader:
            flight.done.wait()
            if flight.error is not None:
                raise flight.error
            return flight.value
        try:
            flight.value = fn()
            return flight.value
        except BaseException as exc:
            flight.error = exc
            raise
        finally:
            with self._lock:
                self._calls.pop(key, None)
            flight.done.set()

    def in_flight(self) -> int:
        with self._lock:
            return len(self._calls)


class _Flight:
    __slots__ = ("done", "value", "error")

    def __init__(self) -> None:
        self.done = threading.Event()
        self.value: Any = None
        self.error: BaseException | None = None


# ---------------------------------------------------------------------------
# Local artifact manifest index
# ---------------------------------------------------------------------------

_MANIFEST_SMALL_BYTES = 16_384
_MANIFEST_HEAD_BYTES = 2_048
_MANIFEST_TAIL_BYTES = 8_192
_CREATED_AT_RE = re.compile(rb'\n  "created_at": ("(?:[^"\\]|\\.)*")')
_WORKFLOW_CONTEXT_RE = re.compile(rb'\n  "workflow_context": (\{.*\n  \}|\{\})\s*\}\s*$', re.DOTALL)


# A file changed within this window may change again without a new mtime
# (coarse filesystem timestamps). Such a signature is not trusted as a cache key.
RACY_WINDOW_NS = 2_000_000_000


def is_racy_mtime(mtime_ns: int) -> bool:
    """True when `mtime_ns` is too recent to prove the file is unchanged."""
    return time.time_ns() - mtime_ns < RACY_WINDOW_NS


def safe_catalog_name(value: str) -> bool:
    """True when `value` is usable as one file name component."""
    return bool(value) and value not in {".", ".."} and not any(ch in value for ch in "/\\\x00")


class ArtifactIndex:
    """Read-only index over the artifact manifests of a local file catalog.

    `FileCatalog.find_artifact_for_workflow_step` parses every manifest in the
    catalog on each call. This class scans the catalog once, keeps
    `(run_id, workflow_step_key) -> newest artifact_id` in memory, and
    rescans only the files that changed when the catalog directory mtime
    changes. Concurrent callers share one scan. It never creates directories.
    """

    def __init__(self, root: Path | str) -> None:
        self.root = Path(root)
        self._lock = Lock()
        self._flight = SingleFlight()
        self._dir_signature: int | None = None
        # file name -> ((mtime_ns, size), (run_id, step_key) | None, created_at, artifact_id)
        self._files: dict[str, tuple[tuple[int, int], tuple[str, str] | None, str, str]] = {}
        self._by_step: dict[tuple[str, str], tuple[str, str]] = {}
        self._manifests: "OrderedDict[str, tuple[tuple[int, int], ArtifactManifest]]" = OrderedDict()
        self._manifest_cache_size = 4096
        self.scans = 0
        self.files_parsed = 0

    # --- direct reads ------------------------------------------------------

    def load(self, artifact_id: str) -> ArtifactManifest | None:
        """Load one manifest by id with a direct file read."""
        if not safe_catalog_name(str(artifact_id)):
            return None
        path = self.root / f"{artifact_id}.json"
        try:
            stat = path.stat()
        except OSError:
            return None
        signature = (stat.st_mtime_ns, stat.st_size)
        with self._lock:
            cached = self._manifests.get(artifact_id)
            if cached is not None and cached[0] == signature:
                self._manifests.move_to_end(artifact_id)
                return cached[1]
        try:
            with path.open("r", encoding="utf-8") as handle:
                manifest = ArtifactManifest.from_dict(json.load(handle))
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if is_racy_mtime(signature[0]):
            return manifest
        with self._lock:
            self._manifests[artifact_id] = (signature, manifest)
            self._manifests.move_to_end(artifact_id)
            while len(self._manifests) > self._manifest_cache_size:
                self._manifests.popitem(last=False)
        return manifest

    # --- indexed lookups ---------------------------------------------------

    def find_for_step(self, *, run_id: str, workflow_step_key: str) -> ArtifactManifest | None:
        """Return the newest manifest recorded for one workflow step."""
        self.ensure_current()
        with self._lock:
            entry = self._by_step.get((str(run_id), str(workflow_step_key)))
        if entry is None:
            return None
        return self.load(entry[1])

    def artifact_ids_for_run(self, run_id: str) -> dict[str, str]:
        """Return `{workflow_step_key: artifact_id}` for one run."""
        self.ensure_current()
        with self._lock:
            return {
                step_key: artifact_id
                for (indexed_run, step_key), (_created, artifact_id) in self._by_step.items()
                if indexed_run == run_id
            }

    def ensure_current(self) -> None:
        """Scan the catalog when its directory changed since the last scan."""
        try:
            signature = self.root.stat().st_mtime_ns
        except OSError:
            signature = None
        if signature is None:
            with self._lock:
                self._files.clear()
                self._by_step.clear()
                self._dir_signature = None
            return
        if signature == self._dir_signature:
            return
        self._flight.do("scan", lambda: self._scan(signature))

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "manifests_indexed": len(self._files),
                "step_keys": len(self._by_step),
                "manifests_cached": len(self._manifests),
                "scans": self.scans,
                "files_parsed": self.files_parsed,
            }

    def _scan(self, signature: int) -> None:
        with self._lock:
            known = dict(self._files)
        files: dict[str, tuple[tuple[int, int], tuple[str, str] | None, str, str]] = {}
        parsed = 0
        try:
            entries = list(os.scandir(self.root))
        except OSError:
            entries = []
        for entry in entries:
            name = entry.name
            if not name.endswith(".json"):
                continue
            try:
                if not entry.is_file():
                    continue
                stat = entry.stat()
            except OSError:
                continue
            file_signature = (stat.st_mtime_ns, stat.st_size)
            previous = known.get(name)
            if previous is not None and previous[0] == file_signature:
                files[name] = previous
                continue
            parsed += 1
            record = _read_manifest_index_record(Path(entry.path), size=stat.st_size)
            if record is None:
                continue
            step, created_at, artifact_id = record
            files[name] = (file_signature, step, created_at, artifact_id)
        by_step: dict[tuple[str, str], tuple[str, str]] = {}
        for _file_signature, step, created_at, artifact_id in files.values():
            if step is None:
                continue
            current = by_step.get(step)
            if current is None or created_at > current[0]:
                by_step[step] = (created_at, artifact_id)
        with self._lock:
            self._files = files
            self._by_step = by_step
            # A scan of a directory that changed moments ago is repeated by
            # the next lookup. A rescan parses only the files that changed.
            self._dir_signature = None if is_racy_mtime(signature) else signature
            self.scans += 1
            self.files_parsed += parsed


def _read_manifest_index_record(
    path: Path,
    *,
    size: int,
) -> tuple[tuple[str, str] | None, str, str] | None:
    """Return `((run_id, workflow_step_key) | None, created_at, artifact_id)`.

    Large manifests are indexed from their first and last bytes: the file
    catalog writes sorted keys, so `created_at` is near the start and
    `workflow_context` is the last top-level key. Any other layout falls back
    to a full parse.
    """
    try:
        with path.open("rb") as handle:
            if size > _MANIFEST_SMALL_BYTES:
                head = handle.read(_MANIFEST_HEAD_BYTES)
                handle.seek(max(0, size - _MANIFEST_TAIL_BYTES))
                tail = handle.read()
                created_match = _CREATED_AT_RE.search(head)
                context_match = _WORKFLOW_CONTEXT_RE.search(tail)
                if created_match is not None and context_match is not None:
                    try:
                        created_at = json.loads(created_match.group(1))
                        context = json.loads(context_match.group(1))
                    except ValueError:
                        context = None
                    if isinstance(context, dict) and isinstance(created_at, str):
                        return _manifest_index_record(context, created_at, path.stem)
                handle.seek(0)
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or "artifact_kind" not in payload:
        return None
    context = payload.get("workflow_context")
    return _manifest_index_record(
        context if isinstance(context, dict) else {},
        str(payload.get("created_at") or ""),
        str(payload.get("artifact_id") or path.stem),
    )


def _manifest_index_record(
    context: dict[str, Any],
    created_at: str,
    artifact_id: str,
) -> tuple[tuple[str, str] | None, str, str]:
    run_id = context.get("run_id")
    step_key = context.get("workflow_step_key")
    step = (str(run_id), str(step_key)) if run_id is not None and step_key is not None else None
    return step, created_at, artifact_id


def _merge_runs(primary, fallback, limit):
    """Dedupe-by-run_id + newest-first merge used when combining pg with
    a local FileCatalog listing."""
    seen = {r.run_id for r in primary}
    merged = list(primary)
    for r in fallback:
        if r.run_id in seen:
            continue
        seen.add(r.run_id)
        merged.append(r)
    merged.sort(key=lambda r: (r.started_at, r.run_id), reverse=True)
    if limit is not None:
        return merged[:limit]
    return merged


class CachedCatalog:
    """Read-through cache over a catalog.

    Only the read methods the dashboard uses are wrapped. Writes (which the
    dashboard never performs) invalidate related entries if called.
    """

    def __init__(
        self,
        inner: Any,
        *,
        pg: Any = None,
        local: Any = None,
        list_ttl: float = 15.0,
        hot_ttl: float = 15.0,
        cold_ttl: float = 3600.0,
        miss_ttl: float = 15.0,
        maxsize: int = 2048,
        artifact_index: ArtifactIndex | None = None,
    ) -> None:
        self._inner = inner
        # Pooled pg path: when set, single-row reads prefer it over the
        # composite. The composite still backs writes and any method pg
        # doesn't implement.
        self._pg = pg
        # Local-only fallback: when pg is attached and returns nothing, we
        # don't want to re-hit Postgres through the composite. A direct
        # FileCatalog lookup here keeps the miss path cheap.
        self._local = local
        self._list_ttl = list_ttl
        self._hot_ttl = hot_ttl
        self._cold_ttl = cold_ttl
        self._miss_ttl = miss_ttl
        self._cache = _TTLCache(maxsize=maxsize)
        if artifact_index is None and local is not None and getattr(local, "root", None) is not None:
            artifact_index = ArtifactIndex(Path(str(local.root)))
        self._artifact_index = artifact_index

    # --- passthrough helpers ------------------------------------------------

    @property
    def inner(self) -> Any:
        return self._inner

    @property
    def artifact_index(self) -> ArtifactIndex | None:
        return self._artifact_index

    def identity(self) -> dict[str, Any]:
        base = {
            "kind": "cached",
            "list_ttl": self._list_ttl,
            "hot_ttl": self._hot_ttl,
            "cold_ttl": self._cold_ttl,
            "stats": self._cache.stats.to_dict(),
        }
        if hasattr(self._inner, "identity"):
            base["inner"] = self._inner.identity()
        return base

    def invalidate_all(self) -> None:
        self._cache.clear()

    def stats(self) -> dict[str, int]:
        return self._cache.stats.to_dict()

    # --- read methods used by the dashboard --------------------------------

    def list_workflow_runs(
        self,
        *,
        workflow_name: str | None = None,
        workflow_hash: str | None = None,
        status: str | None = None,
        limit: int | None = None,
    ) -> list[WorkflowRunRecord]:
        """Return full run records. Not cached: a record embeds its datasets.

        The dashboard index page does not call this method. It reads the
        lightweight summaries instead.
        """
        # When pg is attached, merge pooled Postgres + local FileCatalog
        # directly so we don't open a fresh psycopg connection via the
        # composite's PostgresCatalog child.
        if self._pg is not None:
            try:
                pg_runs = self._pg.list_workflow_runs(
                    workflow_name=workflow_name,
                    workflow_hash=workflow_hash,
                    status=status,
                    limit=limit,
                )
            except Exception:
                pg_runs = None
            if pg_runs is not None:
                local_runs = []
                if self._local is not None:
                    try:
                        local_runs = self._local.list_workflow_runs(
                            workflow_name=workflow_name,
                            workflow_hash=workflow_hash,
                            status=status,
                            limit=limit,
                        )
                    except Exception:
                        local_runs = []
                return _merge_runs(pg_runs, local_runs, limit)
        return self._inner.list_workflow_runs(
            workflow_name=workflow_name,
            workflow_hash=workflow_hash,
            status=status,
            limit=limit,
        )

    def load_workflow_run(self, run_id: str) -> WorkflowRunRecord | None:
        """Return one full run record. Not cached: a record embeds its datasets."""
        # Try local first — disk reads are ~50ms vs ~13s from Neon for runs
        # with large embedded datasets. Also: after report generation, the
        # run is mirrored locally and local is the most up-to-date source.
        value = None
        if self._local is not None:
            value = self._local.load_workflow_run(run_id)
        if value is None and self._pg is not None:
            try:
                value = self._pg.load_workflow_run(run_id)
            except Exception:
                value = None
        if value is None:
            value = self._inner.load_workflow_run(run_id)
        return value

    def list_workflow_steps(self, run_id: str) -> list[WorkflowStepRecord]:
        key = ("list_workflow_steps", run_id)
        cached = self._cache.get(key)
        if cached is not _MISS:
            return cached
        value: list[WorkflowStepRecord] = []
        # Try local FIRST — after report generation the dashboard mirrors
        # step records locally with updated artifact_ids. The local version
        # is strictly more up-to-date than Postgres for any mirrored run.
        if self._local is not None:
            try:
                value = self._local.list_workflow_steps(run_id)
            except Exception:
                value = []
        if not value and self._pg is not None:
            try:
                value = self._pg.list_workflow_steps(run_id)
            except Exception:
                value = []
        if not value:
            value = self._inner.list_workflow_steps(run_id)
        # The TTL does not depend on the run status. A resumed run keeps a
        # terminal status in an older cache entry while its steps change.
        self._cache.put(key, value, min(self._hot_ttl, STEP_LIST_TTL_CAP_SECONDS))
        return value

    def load_artifact(self, artifact_id: str) -> ArtifactManifest | None:
        key = ("load_artifact", artifact_id)
        cached = self._cache.get(key)
        if cached is not _MISS:
            return cached
        # Local first — generated report artifacts are only in the local
        # FileCatalog, not in Postgres.
        value = None
        if self._artifact_index is not None:
            value = self._artifact_index.load(artifact_id)
        elif self._local is not None:
            value = self._local.load_artifact(artifact_id)
        if value is None and self._pg is not None:
            try:
                value = self._pg.load_artifact(artifact_id)
            except Exception:
                value = None
        if value is None:
            value = self._inner.load_artifact(artifact_id)
        ttl = self._cold_ttl if value is not None else self._miss_ttl
        self._cache.put(key, value, ttl)
        return value

    def find_artifact_for_workflow_step(
        self,
        *,
        run_id: str,
        workflow_step_key: str,
    ) -> ArtifactManifest | None:
        key = ("find_artifact_for_workflow_step", run_id, workflow_step_key)
        cached = self._cache.get(key)
        if cached is not _MISS:
            return cached
        value = None
        if self._pg is not None:
            try:
                value = self._pg.find_artifact_for_workflow_step(
                    run_id=run_id, workflow_step_key=workflow_step_key
                )
            except Exception:
                value = None
        remote_consulted = self._pg is not None
        if value is None:
            if self._artifact_index is not None:
                # One indexed scan per catalog instead of one full manifest
                # scan per call.
                value = self._artifact_index.find_for_step(
                    run_id=run_id, workflow_step_key=workflow_step_key
                )
            elif self._local is not None:
                finder = getattr(self._local, "find_artifact_for_workflow_step", None)
                if callable(finder):
                    try:
                        value = finder(run_id=run_id, workflow_step_key=workflow_step_key)
                    except Exception:
                        value = None
        local_covers_inner = self._artifact_index is not None and _is_local_only(self._inner, self._local)
        if value is None and self._pg is None and not local_covers_inner:
            remote_consulted = True
            value = self._inner.find_artifact_for_workflow_step(
                run_id=run_id, workflow_step_key=workflow_step_key
            )
        if value is None:
            # The index tracks the catalog directory, so a purely local miss
            # needs no negative cache entry.
            if remote_consulted:
                self._cache.put(key, value, self._miss_ttl)
        else:
            self._cache.put(key, value, self._cold_ttl)
            self._cache.put(
                ("load_artifact", value.artifact_id), value, self._cold_ttl
            )
        return value

    # Pass-through for any catalog method we don't wrap (defensive — the
    # dashboard shouldn't be calling writes, but this keeps the duck-type).
    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


def _is_local_only(inner: Any, local: Any) -> bool:
    """True when `inner` reads nothing except the `local` catalog."""
    if inner is local:
        return True
    catalogs = getattr(inner, "catalogs", None)
    if catalogs is None:
        return False
    try:
        return all(catalog is local for catalog in catalogs)
    except TypeError:
        return False
