from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from pipelines_v2.api import (
    ActivationPatchSpec,
    Dataset,
    Example,
    GenerationSpec,
    PatchedGenerationSpec,
    ResidualInterventionSite,
    TokenSelector,
    VLLMEngine,
)
from pipelines_v2.core.types import SpecValidationError
from pipelines_v2.engine.vllm.intervene import (
    VLLMInterventionRuntime,
    _run_unpaired,
    run_vllm_intervention_with_runtime,
    vllm_intervention_session_key,
)
from pipelines_v2.engine.vllm.intervention_output import (
    mark_unapplied_patch,
    missing_patch_stats,
    patch_write_issue,
    stats_for_request,
)


class _SamplingParams:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = dict(kwargs)
        self.structured_outputs = None


class _ChatTokenizer:
    def __init__(self) -> None:
        self.chat_template_calls: list[dict[str, Any]] = []

    def apply_chat_template(self, prompt: Any, **kwargs: Any) -> Any:
        self.chat_template_calls.append(dict(kwargs))
        assert isinstance(prompt, list)
        return [11, 22, 33]


class _FakeLLM:
    def __init__(self, outputs: list[Any], *, patch_stats: dict[str, Any] | None = None) -> None:
        self.outputs = list(outputs)
        self.patch_stats = dict(patch_stats or {})
        self.prompts: list[dict[str, Any]] = []
        self.sampling_params: list[Any] = []
        self.applied: list[str] = []

    def generate(self, *, prompts: list[dict[str, Any]], sampling_params: list[Any]) -> list[Any]:
        self.prompts.extend(prompts)
        self.sampling_params.extend(sampling_params)
        return list(self.outputs)

    def apply_model(self, fn: Any) -> list[dict[str, Any]]:
        name = getattr(getattr(fn, "func", fn), "__name__", "")
        self.applied.append(name)
        return [dict(self.patch_stats) if name == "collect_patch_stats" else {}]


def _layer_stats(status: str = "ok", **extra: Any) -> dict[str, Any]:
    return {"layer": 4, "status": status, "operator": "activation_patch", "token_count": 1, **extra}


def _install_fake_vllm(monkeypatch: pytest.MonkeyPatch) -> None:
    vllm_module = types.ModuleType("vllm")
    vllm_module.SamplingParams = _SamplingParams
    monkeypatch.setitem(sys.modules, "vllm", vllm_module)


def _unpaired_spec(
    engine: VLLMEngine,
    *,
    examples: list[Example] | None = None,
    write_site: ResidualInterventionSite | None = None,
) -> PatchedGenerationSpec:
    return PatchedGenerationSpec(
        engine=engine,
        dataset=Dataset.from_examples(
            examples
            or [
                Example(
                    key="target",
                    prompt=[{"role": "user", "content": "ABC"}],
                )
            ],
            name="vllm_unpaired_patch_targets",
        ),
        patch=ActivationPatchSpec(
            write_site=write_site or ResidualInterventionSite(site="resid_post", layers=(4,)),
            target_tokens=TokenSelector.last(),
            strength=0.75,
        ),
        generation=GenerationSpec(enabled=True, max_tokens=2),
    )


def _request_output(*, request_id: str = "req-1-extra") -> Any:
    return types.SimpleNamespace(
        request_id=request_id,
        outputs=[
            types.SimpleNamespace(
                text="patched answer",
                token_ids=[91, 92],
                finish_reason="stop",
            )
        ],
    )


@pytest.mark.unit
@pytest.mark.vllm
def test_stats_for_request_matches_request_id_suffixes_without_prefix_collision() -> None:
    batch_stats = {
        "req-2": {"4": {"marker": "wrong"}},
        "req": {"4": {"marker": "too_broad"}},
        "req-1": {"4": {"marker": "expected"}},
    }

    assert stats_for_request(batch_stats, "req-1-extra") == {"4": {"marker": "expected"}}
    assert stats_for_request({"req-1-extra": {"4": {"marker": "expected"}}}, "req-1") == {
        "4": {"marker": "expected"}
    }
    assert stats_for_request(batch_stats, "missing") == {}


@pytest.mark.unit
@pytest.mark.vllm
def test_vllm_intervention_session_key_tracks_runtime_relevant_engine_config() -> None:
    engine = VLLMEngine(model_id="fake-model", enable_prefix_caching=False, enforce_eager=False)
    spec = _unpaired_spec(engine)
    same_spec = _unpaired_spec(engine)
    wider_engine = VLLMEngine(
        model_id="fake-model",
        enable_prefix_caching=False,
        enforce_eager=False,
        max_num_seqs=2,
    )

    assert vllm_intervention_session_key(engine=engine, spec=spec) == vllm_intervention_session_key(
        engine=engine,
        spec=same_spec,
    )
    assert vllm_intervention_session_key(engine=engine, spec=spec) != vllm_intervention_session_key(
        engine=wider_engine,
        spec=_unpaired_spec(wider_engine),
    )


@pytest.mark.unit
@pytest.mark.vllm
def test_unpaired_patched_generation_forwards_chat_template_kwargs_and_builds_request_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_vllm(monkeypatch)
    engine = VLLMEngine(
        model_id="fake-model",
        enable_prefix_caching=False,
        add_generation_prompt=True,
        extra={"chat_template_kwargs": {"tokenize_extra_flag": "kept"}},
    )
    tokenizer = _ChatTokenizer()
    llm = _FakeLLM([_request_output()], patch_stats={"req-1": {4: _layer_stats()}})

    result = _run_unpaired(
        engine=engine,
        spec=_unpaired_spec(engine),
        llm=llm,
        tokenizer=tokenizer,
        reasoning_parser_instance=None,
        batch_size=8,
    )

    assert result.summary == {"example_count": 1, "patched_count": 1, "skipped_count": 0, "target_count": 1}
    assert result.rows[0]["status"] == "ok"
    assert result.rows[0]["generated_text"] == "patched answer"
    assert result.rows[0]["target_tokens"] == [2]
    assert llm.prompts == [{"prompt_token_ids": [11, 22, 33]}]
    assert tokenizer.chat_template_calls[0]["add_generation_prompt"] is True
    assert tokenizer.chat_template_calls[0]["tokenize_extra_flag"] == "kept"

    activation_patch_spec = llm.sampling_params[0].kwargs["extra_args"]["activation_patch_spec"]
    assert activation_patch_spec["operator"] == "activation_patch"
    assert activation_patch_spec["target_layers"] == [4]
    assert activation_patch_spec["target_positions"] == [2]
    assert activation_patch_spec["source_layer_map"] == {"4": 4}
    assert activation_patch_spec["strength"] == 0.75


@pytest.mark.unit
@pytest.mark.vllm
def test_unpaired_patched_generation_rejects_output_count_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_vllm(monkeypatch)
    engine = VLLMEngine(model_id="fake-model", enable_prefix_caching=False)

    with pytest.raises(RuntimeError, match="patched request outputs"):
        _run_unpaired(
            engine=engine,
            spec=_unpaired_spec(engine),
            llm=_FakeLLM([]),
            tokenizer=_ChatTokenizer(),
            reasoning_parser_instance=None,
            batch_size=8,
        )


@pytest.mark.unit
@pytest.mark.vllm
@pytest.mark.parametrize(
    ("patch_stats", "expected_reason"),
    [
        # The worker recorded nothing for the request.
        ({}, "layer 4: missing_runtime_stats"),
        # The layer hook skipped the write, as resolve_subspace_inputs reports it.
        (
            {"req-1": {4: _layer_stats("skipped", reason="no_selected_components")}},
            "layer 4: skipped (no_selected_components)",
        ),
        # One prefill chunk was written and one was skipped; the merged status is the last chunk's.
        (
            {
                "req-1": {
                    4: _layer_stats(
                        "ok",
                        chunk_count=2,
                        chunk_stats=[
                            _layer_stats("skipped", reason="query_positions_out_of_bounds:3"),
                            _layer_stats("ok"),
                        ],
                    )
                }
            },
            "layer 4: skipped (query_positions_out_of_bounds:3)",
        ),
    ],
)
def test_unpaired_row_is_skipped_unless_every_write_layer_reports_ok(
    monkeypatch: pytest.MonkeyPatch,
    patch_stats: dict[str, Any],
    expected_reason: str,
) -> None:
    _install_fake_vllm(monkeypatch)
    engine = VLLMEngine(model_id="fake-model", enable_prefix_caching=False)

    result = _run_unpaired(
        engine=engine,
        spec=_unpaired_spec(engine),
        llm=_FakeLLM([_request_output()], patch_stats=patch_stats),
        tokenizer=_ChatTokenizer(),
        reasoning_parser_instance=None,
        batch_size=8,
    )

    row = result.rows[0]
    assert result.summary == {"example_count": 1, "patched_count": 0, "skipped_count": 1, "target_count": 1}
    # ToyEngine reports an unapplied patch as a skipped row with a reason and no generation.
    assert row["status"] == "skipped"
    assert row["skip_reason"] == f"patch was not applied at every write layer: {expected_reason}"
    assert "generated_text" not in row
    assert "generated_token_ids" not in row
    assert row["example_key"] == "target"
    assert row["target_tokens"] == [2]
    assert row["patch_stats"]["4"]["layer"] == 4


@pytest.mark.unit
@pytest.mark.vllm
def test_mark_unapplied_patch_keeps_applied_rows_and_strips_paired_generation_output() -> None:
    engine = VLLMEngine(model_id="fake-model", enable_prefix_caching=False)
    spec = _unpaired_spec(engine)
    row = {
        "case_key": "pair-1",
        "example_key": "target",
        "donor_example_key": "donor",
        "status": "ok",
        "skip_reason": "",
        "generated_text": "answer",
        "generated_token_ids": [1],
        "finish_reason": "stop",
        "request_id": "req-1",
        "patch_stats": {"4": _layer_stats()},
        "target_tokens": [2],
        "donor_tokens": [1],
    }

    assert mark_unapplied_patch(dict(row), spec=spec) == row

    skipped = mark_unapplied_patch(
        {**row, "patch_stats": {"4": _layer_stats("skipped", reason="missing_donor_example")}},
        spec=spec,
    )
    assert skipped["status"] == "skipped"
    assert skipped["skip_reason"].endswith("layer 4: skipped (missing_donor_example)")
    assert {"generated_text", "generated_token_ids", "finish_reason"}.isdisjoint(skipped)
    assert skipped["case_key"] == "pair-1" and skipped["request_id"] == "req-1"


@pytest.mark.unit
@pytest.mark.vllm
def test_patch_write_issue_requires_stats_for_each_write_layer() -> None:
    engine = VLLMEngine(model_id="fake-model", enable_prefix_caching=False)
    spec = _unpaired_spec(engine, write_site=ResidualInterventionSite(site="resid_post", layers=(4, 6)))

    assert patch_write_issue(spec=spec, patch_stats={"4": _layer_stats(), "6": _layer_stats()}) == ""
    assert patch_write_issue(spec=spec, patch_stats={"4": _layer_stats()}) == "layer 6: missing_runtime_stats"
    assert (
        patch_write_issue(
            spec=spec,
            patch_stats=missing_patch_stats(spec=spec, target_positions=[2]),
        )
        == "layer 4: missing_runtime_stats; layer 6: missing_runtime_stats"
    )


@pytest.mark.unit
@pytest.mark.vllm
def test_vllm_engine_rejects_write_sites_other_than_resid_post(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_vllm(monkeypatch)
    engine = VLLMEngine(model_id="fake-model", enable_prefix_caching=False)
    resid_post = _unpaired_spec(engine)
    resid_pre = _unpaired_spec(engine, write_site=ResidualInterventionSite(site="resid_pre", layers=(4,)))

    assert engine.planning_errors(resid_post) == ()
    (error,) = engine.planning_errors(resid_pre)
    assert "write_site.site must be 'resid_post', got 'resid_pre'" in error
    assert "resid_pre of block L equals resid_post of block L-1" in error
    assert "layers=(L-1,)" in error

    # Execution must not write resid_post under a resid_pre label when planning was bypassed.
    llm = _FakeLLM([_request_output()], patch_stats={"req-1": {4: _layer_stats()}})
    runtime = VLLMInterventionRuntime(
        engine=engine,
        llm=llm,
        tokenizer=_ChatTokenizer(),
        reasoning_parser_instance=None,
        batch_size=8,
        session_key="test",
    )
    with pytest.raises(SpecValidationError, match="must be 'resid_post'"):
        run_vllm_intervention_with_runtime(runtime=runtime, spec=resid_pre)
    assert llm.prompts == []


@pytest.mark.unit
@pytest.mark.vllm
def test_intervention_run_resets_patch_sources_before_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_vllm(monkeypatch)
    engine = VLLMEngine(model_id="fake-model", enable_prefix_caching=False)
    llm = _FakeLLM([_request_output()], patch_stats={"req-1": {4: _layer_stats()}})
    runtime = VLLMInterventionRuntime(
        engine=engine,
        llm=llm,
        tokenizer=_ChatTokenizer(),
        reasoning_parser_instance=None,
        batch_size=8,
        session_key="test",
    )

    result = run_vllm_intervention_with_runtime(runtime=runtime, spec=_unpaired_spec(engine))

    assert result.summary["patched_count"] == 1
    assert llm.applied[0] == "reset_activation_patch_sources"
    assert llm.applied.index("reset_activation_patch_sources") < llm.applied.index("collect_patch_stats")


@pytest.mark.unit
@pytest.mark.vllm
def test_unpaired_request_payload_states_whether_add_direction_uses_a_subspace() -> None:
    from pipelines_v2.api import AddDirectionPatch
    from pipelines_v2.engine.vllm.intervention_build import unpaired_request_payload

    target = Example(key="target", prompt="unused")
    site = ResidualInterventionSite(site="resid_post", layers=(4,))

    def payload_for(patch: Any) -> dict[str, Any]:
        return unpaired_request_payload(
            spec=types.SimpleNamespace(patch=patch),
            target=target,
            target_positions=[2],
        )

    raw = payload_for(AddDirectionPatch(direction={"kind": "stub"}, write_site=site))
    projected = payload_for(AddDirectionPatch(direction={"kind": "stub"}, subspace={"kind": "stub"}, write_site=site))

    assert raw["direction_uses_subspace"] is False
    assert projected["direction_uses_subspace"] is True
    assert "direction_uses_subspace" not in payload_for(ActivationPatchSpec(write_site=site))


@pytest.mark.unit
def test_compiled_patch_smoke_validator_fails_on_a_row_whose_patch_was_not_applied() -> None:
    from scripts.pipelines_v2_activation_patch_smoke import validate_compiled_patch_smoke

    ok_stats = {"status": "ok", "operator": "project_out", "dispatch": "compiled_custom_op", "token_count": 1}
    ok_row = {"status": "ok", "example_key": "a", "patch_stats": {"24": ok_stats}}
    unapplied_row = {
        "status": "skipped",
        "example_key": "b",
        "skip_reason": "patch was not applied at every write layer: layer 24: missing_runtime_stats",
        "patch_stats": {"24": {"status": "missing_runtime_stats", "operator": "project_out", "token_count": 1}},
    }
    skipped_before_request = {"status": "skipped", "example_key": "c", "skip_reason": "no positions", "patch_stats": {}}

    passed = validate_compiled_patch_smoke(patched={"rows": [ok_row, skipped_before_request]})
    assert passed["payload"]["summary"]["patched_count"] == 1

    with pytest.raises(AssertionError, match="row status='skipped'") as excinfo:
        validate_compiled_patch_smoke(patched={"rows": [ok_row, unapplied_row]})
    assert "'missing_runtime_stats_count': 1" in str(excinfo.value)
