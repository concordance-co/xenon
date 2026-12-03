"""Read-only access to a local file catalog.

`pipelines_v2.storage.local.FileCatalog` creates its directories on every
read (`workflow_steps/{run_id}/` for an unknown run id, for example) and
backfills summary sidecars when the lightweight listing runs. The dashboard
is an observer, so it reads the same files through this module instead:
no method here creates, writes, or renames anything.

Layout (written by `FileCatalog`):

    {root}/{artifact_id}.json                    artifact manifests
    {root}/workflow_runs/{run_id}.json           full run records
    {root}/workflow_run_summaries/{run_id}.json  lightweight run summaries
    {root}/workflow_steps/{run_id}/{step}.json   step records
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Lock
from typing import Any, Collection

from pipelines_v2.dashboard.caching import ArtifactIndex, SingleFlight, is_racy_mtime, safe_catalog_name
from pipelines_v2.dashboard.liveness import RunProgress, progress_signature, read_progress, tail_events
from pipelines_v2.dashboard.payload import StripStats, read_run_file_stripped
from pipelines_v2.storage.artifacts import ArtifactManifest
from pipelines_v2.workflow.records import WorkflowRunRecord, WorkflowStepRecord

RunSignature = tuple[int, int]


class LocalCatalogReader:
    """Reads one local catalog root without side effects."""

    def __init__(self, root: Path | str, *, artifact_index: ArtifactIndex | None = None) -> None:
        self.root = Path(root)
        self.artifacts = artifact_index if artifact_index is not None else ArtifactIndex(self.root)
        self._lock = Lock()
        self._flight = SingleFlight()
        # run_id -> (file signature, summary row)
        self._summaries: dict[str, tuple[RunSignature, dict[str, Any]]] = {}
        # run_id -> (steps dir mtime, records)
        self._steps: dict[str, tuple[int, list[WorkflowStepRecord]]] = {}
        # run_id -> (progress signature, progress)
        self._progress: dict[str, tuple[tuple[int, int], RunProgress]] = {}
        self._cache_limit = 512

    # --- paths and signatures ----------------------------------------------

    def run_path(self, run_id: str) -> Path:
        return self.root / "workflow_runs" / f"{run_id}.json"

    def steps_dir(self, run_id: str) -> Path:
        return self.root / "workflow_steps" / run_id

    def run_file_signature(self, run_id: str) -> RunSignature | None:
        """Return `(mtime_ns, size)` of the run file, or None when it is absent."""
        if not safe_catalog_name(run_id):
            return None
        try:
            stat = self.run_path(run_id).stat()
        except OSError:
            return None
        return (stat.st_mtime_ns, stat.st_size)

    def steps_signature(self, run_id: str) -> int:
        """Return the mtime of the run's step directory (0 when absent).

        Step records are replaced atomically, so every write updates it.
        """
        if not safe_catalog_name(run_id):
            return 0
        try:
            return self.steps_dir(run_id).stat().st_mtime_ns
        except OSError:
            return 0

    def has_run(self, run_id: str) -> bool:
        return self.run_file_signature(run_id) is not None

    # --- run records -------------------------------------------------------

    def load_workflow_run(self, run_id: str) -> WorkflowRunRecord | None:
        """Load the full run record, including embedded dataset examples.

        The caller must not keep the result in a cache.
        """
        if not safe_catalog_name(run_id):
            return None
        try:
            with self.run_path(run_id).open("r", encoding="utf-8") as handle:
                return WorkflowRunRecord.from_dict(json.load(handle))
        except FileNotFoundError:
            return None

    def load_workflow_run_stripped(
        self,
        run_id: str,
        *,
        keep_steps: Collection[str] = (),
    ) -> tuple[WorkflowRunRecord, StripStats] | None:
        """Load a run record without embedded dataset examples.

        Steps named in `keep_steps` keep their examples.
        """
        if not safe_catalog_name(run_id):
            return None
        try:
            record, stats = read_run_file_stripped(self.run_path(run_id), keep_steps=keep_steps)
        except FileNotFoundError:
            return None
        return WorkflowRunRecord.from_dict(record), stats

    # --- step records ------------------------------------------------------

    def list_workflow_steps(self, run_id: str) -> list[WorkflowStepRecord]:
        """Return the step records of one run, ordered by file name."""
        signature = self.steps_signature(run_id)
        if signature == 0:
            return []
        with self._lock:
            cached = self._steps.get(run_id)
        if cached is not None and cached[0] == signature:
            return list(cached[1])
        records: list[WorkflowStepRecord] = []
        try:
            names = sorted(name for name in os.listdir(self.steps_dir(run_id)) if name.endswith(".json"))
        except OSError:
            return []
        for name in names:
            try:
                with (self.steps_dir(run_id) / name).open("r", encoding="utf-8") as handle:
                    records.append(WorkflowStepRecord.from_dict(json.load(handle)))
            except (OSError, ValueError, KeyError, TypeError):
                # A record that is mid-write or damaged. The next read gets it.
                continue
        if not is_racy_mtime(signature):
            with self._lock:
                self._put(self._steps, run_id, (signature, records))
        return list(records)

    # --- artifact manifests ------------------------------------------------

    def load_artifact(self, artifact_id: str) -> ArtifactManifest | None:
        return self.artifacts.load(artifact_id)

    def find_artifact_for_workflow_step(
        self,
        *,
        run_id: str,
        workflow_step_key: str,
    ) -> ArtifactManifest | None:
        return self.artifacts.find_for_step(run_id=run_id, workflow_step_key=workflow_step_key)

    # --- run summaries -----------------------------------------------------

    def list_run_summaries(self) -> list[dict[str, Any]]:
        """Return one summary row for every run in the catalog, unsorted.

        Rows are cached per file and reused while the file is unchanged, so
        a repeat call costs one directory scan.
        """
        run_ids: set[str] = set()
        for directory in ("workflow_run_summaries", "workflow_runs"):
            try:
                with os.scandir(self.root / directory) as entries:
                    for entry in entries:
                        if entry.name.endswith(".json"):
                            run_ids.add(entry.name[:-5])
            except OSError:
                continue
        rows: list[dict[str, Any]] = []
        for run_id in run_ids:
            row = self._summary_for(run_id)
            if row is not None:
                rows.append(row)
        with self._lock:
            for stale in [run_id for run_id in self._summaries if run_id not in run_ids]:
                self._summaries.pop(stale, None)
        return rows

    def _summary_for(self, run_id: str) -> dict[str, Any] | None:
        sidecar = self.root / "workflow_run_summaries" / f"{run_id}.json"
        source = sidecar
        try:
            stat = sidecar.stat()
        except OSError:
            source = self.run_path(run_id)
            try:
                stat = source.stat()
            except OSError:
                return None
        signature = (stat.st_mtime_ns, stat.st_size)
        with self._lock:
            cached = self._summaries.get(run_id)
        if cached is not None and cached[0] == signature:
            return cached[1]
        if source is sidecar:
            row = _read_json_object(sidecar)
            if row is None or "run_id" not in row:
                return None
        else:
            # No sidecar. Build the row once per file version; concurrent
            # callers share the parse.
            row = self._flight.do(("summary", run_id, signature), lambda: self._summary_from_run_file(run_id))
            if row is None:
                return None
        if not is_racy_mtime(signature[0]):
            with self._lock:
                self._summaries[run_id] = (signature, row)
        return row

    def _summary_from_run_file(self, run_id: str) -> dict[str, Any] | None:
        try:
            loaded = self.load_workflow_run_stripped(run_id)
        except (OSError, ValueError, KeyError, TypeError):
            return None
        if loaded is None:
            return None
        record, _stats = loaded
        payload = record.workflow_payload if isinstance(record.workflow_payload, dict) else {}
        steps = payload.get("steps")
        steps = steps if isinstance(steps, (list, tuple)) else ()
        has_report = any(
            isinstance(step, dict) and isinstance(step.get("spec"), dict) and step["spec"].get("kind") == "report"
            for step in steps
        )
        counts: dict[str, int] = {}
        for step_record in self.list_workflow_steps(run_id):
            status = str(step_record.status or "").lower()
            if status:
                counts[status] = counts.get(status, 0) + 1
        return {
            "run_id": record.run_id,
            "workflow_name": record.workflow_name,
            "workflow_hash": record.workflow_hash,
            "workflow_spec_hash": record.workflow_spec_hash,
            "status": record.status,
            "started_at": record.started_at,
            "finished_at": record.finished_at,
            "parent_run_id": record.parent_run_id,
            "error": record.error,
            "has_report": has_report,
            "step_total": max(len(steps), sum(counts.values())),
            "step_counts": counts,
        }

    # --- progress ----------------------------------------------------------

    def read_progress(self, run_id: str) -> RunProgress:
        """Return the progress snapshots of one run."""
        if not safe_catalog_name(run_id):
            return RunProgress()
        signature = progress_signature(self.root, run_id)
        if signature is None:
            return RunProgress()
        with self._lock:
            cached = self._progress.get(run_id)
        if cached is not None and cached[0] == signature:
            return cached[1]
        progress = read_progress(self.root, run_id)
        if not is_racy_mtime(max(signature)):
            with self._lock:
                self._put(self._progress, run_id, (signature, progress))
        return progress

    def tail_events(self, run_id: str, limit: int) -> list[dict[str, Any]]:
        if not safe_catalog_name(run_id):
            return []
        return tail_events(self.root, run_id, limit)

    # --- helpers -----------------------------------------------------------

    def _put(self, cache: dict[str, Any], key: str, value: Any) -> None:
        cache.pop(key, None)
        cache[key] = value
        while len(cache) > self._cache_limit:
            cache.pop(next(iter(cache)))

    def clear(self) -> None:
        with self._lock:
            self._summaries.clear()
            self._steps.clear()
            self._progress.clear()


def _read_json_object(path: Path) -> dict[str, Any] | None:
    try:
        with path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None
