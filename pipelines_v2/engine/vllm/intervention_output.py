"""Output normalization helpers for patched vLLM generation."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from pipelines_v2.operations.interventions import PatchedGenerationSpec

from .capture import _generation_result_from_output


def normalize_generation_output(
    request_output: Any,
    *,
    capture_reasoning: bool,
    reasoning_parser: Any | None,
) -> dict[str, Any]:
    result = _generation_result_from_output(
        request_output,
        capture_reasoning=capture_reasoning,
        reasoning_parser=reasoning_parser,
    )
    payload = {
        "generated_text": str(result.get("text") or ""),
        "generated_token_ids": list(result.get("generated_token_ids") or ()),
        "finish_reason": str(result.get("finish_reason") or ""),
        "request_id": str(result.get("request_id") or ""),
    }
    if "reasoning_text" in result:
        payload["reasoning_text"] = str(result.get("reasoning_text") or "")
    if "structured_output" in result:
        payload["structured_output"] = result.get("structured_output")
    return payload


def stats_for_request(batch_stats: Mapping[str, Any], request_id: str) -> dict[str, Any]:
    if request_id in batch_stats and isinstance(batch_stats[request_id], Mapping):
        return {str(key): dict(value) for key, value in dict(batch_stats[request_id]).items()}
    normalized_request_id = str(request_id)
    prefix_matches: list[tuple[int, Mapping[str, Any]]] = []
    for candidate_id, payload in batch_stats.items():
        candidate_text = str(candidate_id)
        if (
            candidate_text.startswith(f"{normalized_request_id}-")
            or normalized_request_id.startswith(f"{candidate_text}-")
        ) and isinstance(payload, Mapping):
            prefix_matches.append((len(candidate_text), payload))
    if prefix_matches:
        _, payload = max(prefix_matches, key=lambda item: item[0])
        return {str(key): dict(value) for key, value in dict(payload).items()}
    return {}


def missing_patch_stats(
    *,
    spec: PatchedGenerationSpec,
    target_positions: list[int],
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    payload = {
        str(int(write_layer)): {
            "layer": int(write_layer),
            "source_layer": int(spec.patch.source_layer_for(int(write_layer))),
            "status": "missing_runtime_stats",
            "operator": spec.patch.operator,
            "token_count": int(len(target_positions)),
            "query_positions": [int(pos) for pos in target_positions],
        }
        for write_layer in spec.patch.write_site.layers
    }
    if extra:
        for layer_payload in payload.values():
            layer_payload.update(dict(extra))
            if hasattr(spec.patch, "centroid_name"):
                layer_payload["centroid_name"] = str(spec.patch.centroid_name)
            if hasattr(spec.patch, "component_indices_by_layer"):
                layer_payload["selected_component_count"] = int(
                    len(getattr(spec.patch, "component_indices_by_layer", {}).get(int(layer_payload["layer"]), ()))
                )
    return payload


_GENERATION_OUTPUT_FIELDS = (
    "generated_text",
    "generated_token_ids",
    "finish_reason",
    "reasoning_text",
    "structured_output",
)


def patch_write_issue(*, spec: PatchedGenerationSpec, patch_stats: Mapping[str, Any]) -> str:
    """Return why a request was not patched at every write layer, or ``""``.

    A write layer is applied only when its stats, and the stats of each of its
    prefill chunks, report ``status == "ok"``. A layer with no stats counts as
    ``missing_runtime_stats``.
    """
    issues: list[str] = []
    for write_layer in spec.patch.write_site.layers:
        layer_stats = patch_stats.get(str(int(write_layer)))
        if not isinstance(layer_stats, Mapping):
            issues.append(f"layer {int(write_layer)}: missing_runtime_stats")
            continue
        chunk_stats = layer_stats.get("chunk_stats")
        chunks = [item for item in chunk_stats if isinstance(item, Mapping)] if isinstance(chunk_stats, list) else []
        for item in chunks or [layer_stats]:
            status = str(item.get("status") or "unknown")
            if status == "ok":
                continue
            reason = str(item.get("reason") or "")
            issues.append(f"layer {int(write_layer)}: {status}" + (f" ({reason})" if reason else ""))
            break
    return "; ".join(issues)


def mark_unapplied_patch(row: dict[str, Any], *, spec: PatchedGenerationSpec) -> dict[str, Any]:
    """Mark ``row`` as skipped unless every write layer reports an applied patch.

    The generation of such a request is not a patched result. Its output fields
    are removed, as in ``ToyEngine`` skip rows. ``patch_stats`` keeps the detail.
    """
    issue = patch_write_issue(spec=spec, patch_stats=row.get("patch_stats") or {})
    if not issue:
        return row
    marked = {key: value for key, value in row.items() if key not in _GENERATION_OUTPUT_FIELDS}
    marked["status"] = "skipped"
    marked["skip_reason"] = f"patch was not applied at every write layer: {issue}"
    return marked


def iter_batches(items: list[dict[str, Any]], batch_size: int) -> list[list[dict[str, Any]]]:
    return [items[index : index + batch_size] for index in range(0, len(items), batch_size)]


__all__ = [
    "iter_batches",
    "mark_unapplied_patch",
    "missing_patch_stats",
    "normalize_generation_output",
    "patch_write_issue",
    "stats_for_request",
]
