from __future__ import annotations

import os
from types import SimpleNamespace

from pipelines_v2.api import (
    Dataset,
    Example,
    GenerationRunSpec,
    GenerationSpec,
    InterchangePatch,
    PatchedGenerationSpec,
    ProjectOutPatch,
    ResidualInterventionSite,
    ResidualSite,
    TokenSelector,
    VLLMEngine,
)
from pipelines_v2.engine.vllm.session import build_vllm_session_llm_kwargs, vllm_session_key
from pipelines_v2.engine.vllm.activation_patch_request_worker import (
    ActivationPatchGPUModelRunner,
    ActivationPatchRequestHelper,
    compiled_operator_hint_from_config,
    force_v1_model_runner_for_activation_patching,
)
from pipelines_v2.engine.vllm import activation_patch_request_worker
from pipelines_v2.operations.capture import CaptureSpec


def test_vllm_session_builds_superset_runtime_for_capture_generation_and_patching() -> None:
    engine = VLLMEngine(
        model_id="Qwen/Qwen3-test",
        enforce_eager=False,
        enable_prefix_caching=False,
        max_num_seqs=4,
        max_num_batched_tokens=4096,
    )
    dataset = Dataset.from_examples(
        [
            Example(key="a", prompt="alpha", labels={"class": "positive"}, case_key="case"),
            Example(key="b", prompt="bravo", labels={"class": "negative"}, case_key="case"),
        ]
    )
    capture = CaptureSpec(
        engine=engine,
        dataset=dataset,
        sites=[
            ResidualSite(name="resid_a", site="resid_post", layers=(2,)),
            ResidualSite(name="resid_b", site="resid_post", layers=(0,)),
        ],
        generation=GenerationSpec(
            enabled=True,
            max_tokens=4,
            capture_reasoning=True,
            capture_generated_tokens=True,
        ),
    )
    generation = GenerationRunSpec(
        engine=engine,
        dataset=dataset,
        generation=GenerationSpec(enabled=True, max_tokens=2),
    )
    patch = PatchedGenerationSpec(
        engine=engine,
        dataset=dataset,
        patch=ProjectOutPatch(
            write_site=ResidualInterventionSite(site="resid_post", layers=(4,)),
            target_tokens=TokenSelector.last(),
            subspace={"layers": {"4": {"components": []}}},
        ),
        generation=GenerationSpec(enabled=True, max_tokens=2),
    )
    paired_patch = PatchedGenerationSpec(
        engine=engine,
        dataset=dataset,
        patch=InterchangePatch(
            write_site=ResidualInterventionSite(site="resid_post", layers=(4,)),
            target_tokens=TokenSelector.last(),
            activation_bank={"layers": {}},
            donor_tokens=TokenSelector.last(),
        ),
        pair_by=dataset.cases("case_key"),
        target_when=dataset.labels("class").equals("positive"),
        donor_when=dataset.labels("class").equals("negative"),
        generation=GenerationSpec(enabled=True, max_tokens=2),
    )

    kwargs, reasoning_parser, tempdir = build_vllm_session_llm_kwargs(
        engine=engine,
        specs=(capture, generation, patch, paired_patch),
    )
    try:
        assert kwargs["worker_cls"] == "pipelines_v2.engine.vllm.activation_patch_request_worker.ActivationPatchGPUWorker"
        assert kwargs["max_num_seqs"] == 4
        assert kwargs["max_num_batched_tokens"] == 4096
        assert kwargs["compilation_config"]["custom_ops"] == ["none", "+activation_patch_hidden_states"]
        assert kwargs["additional_config"]["xenon_activation_patch_compiled_operator"] == "subspace"
        assert kwargs["speculative_config"]["draft_model_config"]["hf_config"][
            "eagle_aux_hidden_state_layer_ids"
        ] == [1, 3]
        assert kwargs["kv_transfer_config"]["kv_connector"] == "ExampleHiddenStatesConnector"
        assert "kv_connector_module_path" not in kwargs["kv_transfer_config"]
        assert reasoning_parser == "qwen3"
        assert vllm_session_key(engine=engine, specs=(capture, generation, patch, paired_patch)) == vllm_session_key(
            engine=engine,
            specs=(generation, capture, paired_patch, patch),
        )
    finally:
        if tempdir is not None:
            tempdir.cleanup()


def test_vllm_session_forwards_allowed_extra_llm_kwargs() -> None:
    engine = VLLMEngine(
        model_id="fake-model",
        enforce_eager=True,
        extra={"attention_backend": "FLASH_ATTN"},
    )

    kwargs, _, tempdir = build_vllm_session_llm_kwargs(engine=engine, specs=())
    try:
        assert kwargs["attention_backend"] == "FLASH_ATTN"
    finally:
        if tempdir is not None:
            tempdir.cleanup()


def test_activation_patch_worker_reads_compiled_operator_hint_from_additional_config() -> None:
    class _Config:
        additional_config = {"xenon_activation_patch_compiled_operator": "subspace"}

    assert compiled_operator_hint_from_config(_Config()) == "subspace"


def test_activation_patch_worker_forces_v1_model_runner_before_engine_construction(
    monkeypatch,
) -> None:
    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "1")

    force_v1_model_runner_for_activation_patching()

    assert os.environ["VLLM_USE_V2_MODEL_RUNNER"] == "0"


def test_activation_patch_runner_preserves_vllm_deferred_state_correction(
    monkeypatch,
) -> None:
    def correction() -> None:
        return None

    monkeypatch.setattr(
        activation_patch_request_worker.GPUModelRunner,
        "_update_states",
        lambda _runner, _scheduler_output: correction,
        raising=False,
    )
    runner = object.__new__(ActivationPatchGPUModelRunner)
    runner.activation_patch_request_helper = ActivationPatchRequestHelper()
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[],
        finished_req_ids=set(),
    )

    assert runner._update_states(scheduler_output) is correction


def test_session_rejects_overlong_prompt_before_loading_weights(monkeypatch):
    import sys
    import pytest
    from contextlib import nullcontext
    from pipelines_v2.core.types import SpecValidationError
    from pipelines_v2.engine.vllm.session import build_vllm_session_runtime

    tokenizer = lambda text, **kwargs: SimpleNamespace(input_ids=list(range(len(text))))
    calls = []
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: tokenizer),
    ))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=lambda **kwargs: calls.append(kwargs)))
    monkeypatch.setattr("pipelines_v2.engine.vllm.model_load_progress.enable_model_load_progress", lambda *args: None)
    monkeypatch.setattr("pipelines_v2.engine.vllm.model_load_progress.model_load_progress_monitor", lambda *args: nullcontext())
    engine = VLLMEngine(model_id="test", max_model_len=4)
    spec = GenerationRunSpec(
        engine=engine, dataset=Dataset.from_examples([Example(key="too_long", prompt="abcdef")]),
        generation=GenerationSpec(enabled=True, max_tokens=1),
    )
    with pytest.raises(SpecValidationError, match="too_long"):
        build_vllm_session_runtime(engine=engine, specs=(spec,))
    # A resolved batch must also be checked when the session's original specs were deferred.
    with pytest.raises(SpecValidationError, match="too_long"):
        build_vllm_session_runtime(engine=engine, specs=(), preflight_spec=spec)
    assert calls == []


def test_reused_session_checks_new_batches_before_generation(monkeypatch):
    import pytest
    from pipelines_v2.core.types import SpecValidationError
    from pipelines_v2.engine.vllm.capture import run_vllm_capture_with_runtime

    engine = VLLMEngine(model_id="test", max_model_len=4)
    spec = CaptureSpec(
        engine=engine, dataset=Dataset.from_examples([Example(key="late_long", prompt="abcdef")]),
        generation=GenerationSpec(enabled=True, max_tokens=1),
    )
    runtime = SimpleNamespace(
        engine=engine,
        tokenizer=lambda text, **kwargs: SimpleNamespace(input_ids=list(range(len(text)))),
    )
    monkeypatch.setattr("pipelines_v2.engine.vllm.capture._run_vllm_capture_loaded",
                        lambda **kwargs: pytest.fail("Overlong prompt reached generation"))
    with pytest.raises(SpecValidationError, match="late_long"):
        run_vllm_capture_with_runtime(runtime=runtime, spec=spec)


def test_single_step_capture_and_generation_load_the_engine_dtype_revision_and_seed(monkeypatch):
    import sys
    import pytest
    from contextlib import nullcontext

    class _StopBeforeLoad(Exception):
        pass

    calls = []

    def _fake_llm(**kwargs):
        calls.append(kwargs)
        raise _StopBeforeLoad()

    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kwargs: object()),
    ))
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(LLM=_fake_llm))
    monkeypatch.setattr("pipelines_v2.engine.vllm.capture._preflight_spec_prompt_lengths", lambda **kwargs: None)
    monkeypatch.setattr("pipelines_v2.engine.vllm.model_load_progress.enable_model_load_progress", lambda *args: None)
    monkeypatch.setattr("pipelines_v2.engine.vllm.model_load_progress.model_load_progress_monitor", lambda *args: nullcontext())
    engine = VLLMEngine(
        model_id="Qwen/Qwen3-0.6B", dtype="float32", revision="deadbeef", model_seed=7,
        enable_prefix_caching=False, extra={"attention_backend": "FLASH_ATTN"},
    )
    dataset = Dataset.from_examples([Example(key="a", prompt="hi")])
    capture = CaptureSpec(
        engine=engine, dataset=dataset, generation=GenerationSpec(enabled=True, max_tokens=1),
    )
    generation = GenerationRunSpec(
        engine=engine, dataset=dataset, generation=GenerationSpec(enabled=True, max_tokens=1),
    )

    with pytest.raises(_StopBeforeLoad):
        engine.capture(capture)
    with pytest.raises(_StopBeforeLoad):
        engine.generate(generation)

    # semantic_identity() records these fields, so the single-step path must load them.
    identity = engine.semantic_identity()
    assert (identity["dtype"], identity["revision"], identity["model_seed"]) == ("float32", "deadbeef", 7)
    session_kwargs, _, tempdir = build_vllm_session_llm_kwargs(engine=engine, specs=(capture,))
    assert tempdir is None
    for standalone_kwargs in calls:
        assert standalone_kwargs["dtype"] == "float32"
        assert standalone_kwargs["revision"] == "deadbeef"
        assert standalone_kwargs["seed"] == 7
        # One helper builds both paths, so they cannot diverge.
        assert standalone_kwargs == session_kwargs
    assert len(calls) == 2
