"""Normalize persisted run/step/workflow records into API response models.

The dashboard groups operation kinds into a small set of "families" for
grouped views and graph node colors. `family_for_kind` derives the family
from the operation registry where the registry knows the kind, so a new
operation kind needs no dashboard edit. A kind nothing recognizes has the
family `other`; no step has a null family.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from pipelines_v2.dashboard.liveness import RunLiveness, step_display_status
from pipelines_v2.dashboard.models import (
    DagEdge,
    DagNode,
    PayloadStripInfo,
    RunDetail,
    RunSummary,
    StepCounts,
    StepSummary,
)
from pipelines_v2.workflow.records import WorkflowRunRecord, WorkflowStepRecord
from pipelines_v2.workflow.specs import WorkflowStep

# Every family value the API can return.
FAMILIES: tuple[str, ...] = (
    "capture",
    "generation",
    "intervention",
    "derive",
    "readout",
    "representation",
    "mechinterp",
    "attribution",
    "report",
    "other",
)
OTHER_FAMILY = "other"

# Operation kind -> family. Kept as a table so the mapping is visible in one
# place and easy to audit against `pipelines_v2.operations`. Kinds that are
# absent here are derived from the operation registry (see `family_for_kind`).
_KIND_FAMILY: dict[str, str] = {
    "capture": "capture",
    "pair_delta": "derive",
    "label_map": "derive",
    "label_fields": "derive",
    "transform": "derive",
    "probe": "readout",
    "transfer_probe": "readout",
    "text_baseline": "readout",
    "residualized_probe": "readout",
    "persisted_probe_import": "readout",
    "persisted_probe_inference": "readout",
    "direction": "representation",
    "basis": "representation",
    "centroid": "representation",
    "subspace": "representation",
    "geometry": "representation",
    "activation_patch": "representation",
    "generation_run": "generation",
    "diffusion_generate": "generation",
    "diffusion_capture": "capture",
    "crosscoder_pair_capture": "capture",
    "patched_generation": "intervention",
    "patch_comparison": "intervention",
    "activation_bank": "intervention",
    "explicit_path_mask": "intervention",
    "diffusion_intervene": "intervention",
    "coordinate_import": "mechinterp",
    "projection": "mechinterp",
    "projection_calibration": "mechinterp",
    "assistant_axis_precomputed_coordinate": "mechinterp",
    "assistant_axis_vector": "mechinterp",
    "assistant_axis_score": "mechinterp",
    "emotion_precomputed_vector_space": "mechinterp",
    "emotion_vector_space": "mechinterp",
    "emotion_score": "mechinterp",
    "emotion_direction": "mechinterp",
    "emotion_geometry": "mechinterp",
    "recognition_microscope": "mechinterp",
    "report": "report",
}

# Registry placement -> family. `artifact` placement says nothing about the
# family, so it is absent.
_PLACEMENT_FAMILY: dict[str, str] = {
    "capture": "capture",
    "generation": "generation",
    "intervention": "intervention",
}

# Module that defines the spec class -> family (longest prefix first).
_MODULE_FAMILY: tuple[tuple[str, str], ...] = (
    ("pipelines_v2.operations.attribution", "attribution"),
    ("pipelines_v2.operations.circuit_tracer", "attribution"),
    ("pipelines_v2.operations.graphs", "attribution"),
    ("pipelines_v2.operations.capture", "capture"),
    ("pipelines_v2.operations.derive", "derive"),
    ("pipelines_v2.operations.readouts", "readout"),
    ("pipelines_v2.operations.representation", "representation"),
    ("pipelines_v2.operations.projections", "mechinterp"),
    ("pipelines_v2.operations.interventions", "intervention"),
    ("pipelines_v2.operations.reports", "report"),
    ("pipelines_v2.mechinterp", "mechinterp"),
)

# Kind name prefix -> family, for kinds whose loader is lazy (the registry
# then exposes no spec class to inspect).
_PREFIX_FAMILY: tuple[tuple[str, str], ...] = (
    ("assistant_axis_", "mechinterp"),
    ("emotion_", "mechinterp"),
    ("refusal_", "mechinterp"),
    ("truthfulness_", "mechinterp"),
    ("sae_", "representation"),
    ("crosscoder_", "representation"),
)

_family_cache: dict[str, str] = {}


def family_for_kind(kind: str | None) -> str:
    """Return the family of an operation kind. Never returns None."""
    if not kind:
        return OTHER_FAMILY
    cached = _family_cache.get(kind)
    if cached is not None:
        return cached
    family = _KIND_FAMILY.get(kind)
    registered = True
    if family is None:
        family, registered = _family_from_registry(kind)
    if family is None:
        family = next((value for prefix, value in _PREFIX_FAMILY if kind.startswith(prefix)), None)
    if family is None:
        family = OTHER_FAMILY
    # An unregistered kind may be registered later in this process. Do not
    # pin `other` for it.
    if registered or family != OTHER_FAMILY:
        _family_cache[kind] = family
    return family


def _family_from_registry(kind: str) -> tuple[str | None, bool]:
    """Return `(family, kind_is_registered)` from the operation registry."""
    try:
        from pipelines_v2.operations.registry import operation_registration

        registration = operation_registration(kind)
    except Exception:
        return None, False
    if registration is None:
        return None, False
    family = _PLACEMENT_FAMILY.get(str(registration.placement))
    if family is not None:
        return family, True
    if "attribution" in str(registration.artifact_kind):
        return "attribution", True
    owner = getattr(registration.loader, "__self__", None)
    module = str(getattr(owner, "__module__", "") or "")
    for prefix, value in _MODULE_FAMILY:
        if module == prefix or module.startswith(prefix + "."):
            return value, True
    return None, True


def _step_kind_from_payload(step_payload: Mapping[str, Any]) -> str | None:
    spec = step_payload.get("spec")
    if not isinstance(spec, Mapping):
        return None
    kind = spec.get("kind")
    return str(kind) if kind is not None else None


def _has_report_step(workflow_payload: Mapping[str, Any]) -> bool:
    steps = workflow_payload.get("steps", ()) if isinstance(workflow_payload, Mapping) else ()
    for step in steps:
        if not isinstance(step, Mapping):
            continue
        if _step_kind_from_payload(step) == "report":
            return True
    return False


def declared_step_count(workflow_payload: Mapping[str, Any] | None) -> int:
    """Return the number of steps the workflow payload declares."""
    steps = workflow_payload.get("steps", ()) if isinstance(workflow_payload, Mapping) else ()
    if not isinstance(steps, (list, tuple)):
        return 0
    return sum(1 for step in steps if isinstance(step, Mapping) and step.get("name") is not None)


# ---------------------------------------------------------------------------
# Step counts
# ---------------------------------------------------------------------------

_COUNT_BUCKETS = frozenset({"completed", "failed", "running", "reused", "pending", "blocked", "cancelled"})


def step_counts_from_histogram(
    status_counts: Mapping[str, int],
    *,
    declared_total: int | None = None,
) -> StepCounts:
    """Build `StepCounts` from `{status: count}` of the recorded steps.

    `total` is the declared step count. A declared step with no record
    counts as `pending`. When more steps are recorded than declared (or the
    declared count is unknown), `total` is the recorded count.
    """
    counts = StepCounts(total=0)
    recorded = 0
    for status, n in status_counts.items():
        key = str(status or "").lower()
        if key == "canceled":
            key = "cancelled"
        value = int(n)
        if value <= 0:
            continue
        recorded += value
        if key in _COUNT_BUCKETS:
            setattr(counts, key, getattr(counts, key) + value)
        else:
            counts.other += value
    total = max(int(declared_total or 0), recorded)
    counts.pending += total - recorded
    counts.total = total
    return counts


def tally_step_counts(
    steps: Iterable[Any],
    *,
    declared_total: int | None = None,
) -> StepCounts:
    """Tally `StepCounts` from objects that have a `status` attribute."""
    histogram: dict[str, int] = {}
    for step in steps:
        status = str(getattr(step, "status", "") or "").lower()
        histogram[status] = histogram.get(status, 0) + 1
    return step_counts_from_histogram(histogram, declared_total=declared_total)


# ---------------------------------------------------------------------------
# Run summaries
# ---------------------------------------------------------------------------


def build_run_summary(
    run: WorkflowRunRecord,
    steps: list[WorkflowStepRecord],
    *,
    liveness: RunLiveness | None = None,
) -> RunSummary:
    payload = run.workflow_payload if isinstance(run.workflow_payload, Mapping) else {}
    declared = {
        str(step.get("name"))
        for step in (payload.get("steps") or ())
        if isinstance(step, Mapping) and step.get("name") is not None
    }
    recorded = {record.step_name for record in steps}
    return _run_summary(
        run,
        counts=tally_step_counts(steps, declared_total=len(declared | recorded)),
        has_report=_has_report_step(payload),
        liveness=liveness,
    )


def build_run_summary_from_counts(
    run: WorkflowRunRecord,
    status_counts: Mapping[str, int],
    *,
    liveness: RunLiveness | None = None,
) -> RunSummary:
    """Build a RunSummary from pre-aggregated `{status: count}` pairs."""
    payload = run.workflow_payload if isinstance(run.workflow_payload, Mapping) else {}
    return _run_summary(
        run,
        counts=step_counts_from_histogram(status_counts, declared_total=declared_step_count(payload)),
        has_report=_has_report_step(payload),
        liveness=liveness,
    )


def _run_summary(
    run: WorkflowRunRecord,
    *,
    counts: StepCounts,
    has_report: bool,
    liveness: RunLiveness | None,
) -> RunSummary:
    summary = RunSummary(
        run_id=run.run_id,
        workflow_name=run.workflow_name,
        workflow_hash=run.workflow_hash,
        workflow_spec_hash=run.workflow_spec_hash,
        status=run.status,
        started_at=run.started_at,
        finished_at=run.finished_at,
        parent_run_id=run.parent_run_id,
        error=run.error,
        step_counts=counts,
        has_report=has_report,
    )
    return apply_run_liveness(summary, liveness) if liveness is not None else summary


def apply_run_liveness(summary: RunSummary, liveness: RunLiveness) -> RunSummary:
    """Return `summary` with the derived liveness fields set."""
    return summary.model_copy(
        update={
            "display_status": liveness.display_status,
            "is_stale": liveness.is_stale,
            "last_activity_at": liveness.last_activity_at,
            "last_activity_source": liveness.last_activity_source,
        }
    )


# ---------------------------------------------------------------------------
# Run detail
# ---------------------------------------------------------------------------


def _index_workflow_steps(workflow_payload: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    steps = workflow_payload.get("steps", ()) if isinstance(workflow_payload, Mapping) else ()
    for step in steps:
        if not isinstance(step, Mapping):
            continue
        name = step.get("name")
        if name is None:
            continue
        out[str(name)] = dict(step)
    return out


@dataclass(frozen=True, slots=True)
class RunSkeleton:
    """Everything `build_run_detail` derives from the workflow payload alone.

    The payload of a run does not change while its steps execute, so the
    server computes this once per run file version and joins it with fresh
    step records on each rebuild.
    """

    workflow_payload: dict[str, Any]
    workflow_index: dict[str, dict[str, Any]]
    declared_deps: dict[str, tuple[str, ...]]
    resolved_deps: dict[str, tuple[str, ...]]
    has_report: bool


def collect_step_refs(value: Any) -> set[str]:
    """Walk a raw spec payload and return the step names it references.

    Mirrors the ref shapes produced by `to_dict()` (StepRef, StepFeatureRef,
    StepLabelRef) without importing the spec classes, so it works on payloads
    of operation kinds this process cannot rehydrate.
    """
    out: set[str] = set()
    if isinstance(value, Mapping):
        if "step" in value and isinstance(value.get("step"), str) and (
            "output" in value or "feature_name" in value or "label_name" in value
        ):
            out.add(str(value["step"]))
            return out
        for v in value.values():
            out.update(collect_step_refs(v))
    elif isinstance(value, (list, tuple)):
        for v in value:
            out.update(collect_step_refs(v))
    return out


def build_run_skeleton(run: WorkflowRunRecord) -> RunSkeleton:
    workflow_payload = dict(run.workflow_payload) if run.workflow_payload else {}
    workflow_index = _index_workflow_steps(workflow_payload)

    # Resolved edges come from rehydrating each step — StepRef /
    # StepFeatureRef / StepLabelRef inference then produces the same edges
    # the orchestrator executed against. Steps are rehydrated one at a time:
    # a step that cannot be rehydrated (an operation kind this process does
    # not know, or a spec that rejects a dataset whose examples were
    # stripped) falls back to the refs found in its raw payload, and the
    # other steps keep their exact edges.
    resolved_deps: dict[str, tuple[str, ...]] = {}
    declared_deps: dict[str, tuple[str, ...]] = {}
    for name, raw in workflow_index.items():
        declared_deps[name] = tuple(str(d) for d in raw.get("depends_on", ()) or ())
        try:
            step = WorkflowStep.from_dict(raw)
        except Exception:
            inferred = collect_step_refs(raw.get("spec"))
            resolved_deps[name] = tuple(sorted(set(declared_deps[name]) | inferred))
        else:
            resolved_deps[name] = step.resolved_depends_on()
            declared_deps[name] = tuple(step.depends_on)
    return RunSkeleton(
        workflow_payload=workflow_payload,
        workflow_index=workflow_index,
        declared_deps=declared_deps,
        resolved_deps=resolved_deps,
        has_report=_has_report_step(workflow_payload),
    )


def build_run_detail(
    run: WorkflowRunRecord,
    step_records: list[WorkflowStepRecord],
    *,
    skeleton: RunSkeleton | None = None,
    liveness: RunLiveness | None = None,
    payload_stripped: PayloadStripInfo | None = None,
) -> RunDetail:
    if skeleton is None:
        skeleton = build_run_skeleton(run)
    workflow_index = skeleton.workflow_index
    declared_deps = skeleton.declared_deps
    resolved_deps = skeleton.resolved_deps

    # Steps come from the step records, ordered by (step_index, step_name).
    # If the workflow had no execution yet and records are empty, fall back to
    # the workflow payload order so the graph still renders.
    steps: list[StepSummary] = []
    if step_records:
        records_by_name: dict[str, WorkflowStepRecord] = {r.step_name: r for r in step_records}
        ordered_names = list(dict.fromkeys(r.step_name for r in step_records))
        # Include any workflow-declared steps with no record yet (pending).
        for name in workflow_index:
            if name not in records_by_name:
                ordered_names.append(name)
    else:
        records_by_name = {}
        ordered_names = list(workflow_index.keys())

    for idx, name in enumerate(ordered_names):
        record = records_by_name.get(name)
        wf_step = workflow_index.get(name, {})
        kind = _step_kind_from_payload(wf_step)
        runner = (
            record.runner
            if record is not None
            else str(wf_step.get("runner", ""))
        )
        steps.append(
            StepSummary(
                step_name=name,
                step_index=record.step_index if record is not None else idx,
                runner=runner,
                status=(record.status if record is not None else "pending"),
                spec_kind=kind,
                family=family_for_kind(kind),
                artifact_id=record.artifact_id if record is not None else None,
                artifact_kind=record.artifact_kind if record is not None else None,
                started_at=record.started_at if record is not None else None,
                finished_at=record.finished_at if record is not None else None,
                runtime_app_id=record.runtime_app_id if record is not None else None,
                reused_from_run_id=record.reused_from_run_id if record is not None else None,
                reused_from_artifact_id=record.reused_from_artifact_id if record is not None else None,
                step_semantic_hash=record.step_semantic_hash if record is not None else None,
                step_spec_hash=record.step_spec_hash if record is not None else None,
                depends_on=list(declared_deps.get(name, ())),
                resolved_depends_on=list(resolved_deps.get(name, ())),
            )
        )

    nodes = [
        DagNode(
            id=s.step_name,
            step_name=s.step_name,
            runner=s.runner,
            spec_kind=s.spec_kind,
            family=s.family,
            status=s.status,
            artifact_id=s.artifact_id,
            artifact_kind=s.artifact_kind,
            reused=s.reused_from_run_id is not None,
            runtime_app_id=s.runtime_app_id,
        )
        for s in steps
    ]

    edges: list[DagEdge] = []
    node_ids = {n.id for n in nodes}
    for s in steps:
        declared_set = set(s.depends_on)
        for dep in s.resolved_depends_on:
            if dep not in node_ids:
                continue
            edges.append(
                DagEdge(
                    source=dep,
                    target=s.step_name,
                    kind="declared" if dep in declared_set else "resolved",
                )
            )

    # Count against the unified step list: every declared step is in it, and
    # a declared step with no record is `pending`.
    run_summary = _run_summary(
        run,
        counts=tally_step_counts(steps, declared_total=len(steps)),
        has_report=skeleton.has_report,
        liveness=None,
    )
    detail = RunDetail(
        run=run_summary,
        workflow_payload=skeleton.workflow_payload,
        payload_stripped=payload_stripped,
        nodes=nodes,
        edges=edges,
        steps=steps,
    )
    return apply_liveness(detail, liveness) if liveness is not None else detail


def apply_liveness(detail: RunDetail, liveness: RunLiveness) -> RunDetail:
    """Return `detail` with the derived liveness fields of the run and steps set."""
    run = apply_run_liveness(detail.run, liveness)

    def shown(status: str) -> str:
        return step_display_status(status, run_status=run.status, run_is_stale=run.is_stale)

    steps = [
        step if shown(step.status) == step.display_status else step.model_copy(update={"display_status": shown(step.status)})
        for step in detail.steps
    ]
    nodes = [
        node if shown(node.status) == node.display_status else node.model_copy(update={"display_status": shown(node.status)})
        for node in detail.nodes
    ]
    return detail.model_copy(update={"run": run, "steps": steps, "nodes": nodes})
