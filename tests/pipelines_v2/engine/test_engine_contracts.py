from __future__ import annotations

from pathlib import Path

import pytest

from pipelines_v2.engine import ToyEngine
from pipelines_v2.runtime import LocalRunner
from pipelines_v2.testing import EngineRunnerContractSuite


@pytest.mark.contract
@pytest.mark.integration_local
def test_toy_engine_satisfies_capture_contract(tmp_path: Path) -> None:
    EngineRunnerContractSuite(
        runner_factory=LocalRunner,
        engine_factory=lambda: ToyEngine(sequence_length=8),
    ).run_capture_contract(tmp_path)


@pytest.mark.contract
@pytest.mark.integration_local
def test_toy_engine_satisfies_generation_contract(tmp_path: Path) -> None:
    EngineRunnerContractSuite(
        runner_factory=LocalRunner,
        engine_factory=lambda: ToyEngine(sequence_length=8),
    ).run_generation_contract(tmp_path)


@pytest.mark.contract
@pytest.mark.integration_local
def test_toy_engine_satisfies_project_out_contract(tmp_path: Path) -> None:
    EngineRunnerContractSuite(
        runner_factory=LocalRunner,
        engine_factory=lambda: ToyEngine(sequence_length=8),
    ).run_project_out_contract(tmp_path)


@pytest.mark.contract
@pytest.mark.integration_local
def test_toy_engine_satisfies_unpaired_patch_operator_contracts(tmp_path: Path) -> None:
    EngineRunnerContractSuite(
        runner_factory=LocalRunner,
        engine_factory=lambda: ToyEngine(sequence_length=8),
    ).run_unpaired_patch_operator_contracts(tmp_path)


@pytest.mark.contract
@pytest.mark.integration_local
def test_toy_engine_satisfies_paired_patch_operator_contracts(tmp_path: Path) -> None:
    EngineRunnerContractSuite(
        runner_factory=LocalRunner,
        engine_factory=lambda: ToyEngine(sequence_length=8),
    ).run_paired_patch_operator_contracts(tmp_path)


@pytest.mark.integration_local
def test_toy_add_direction_with_subspace_but_no_subspace_weights_is_skipped(tmp_path: Path) -> None:
    # VLLMEngine reports the same case as a skipped layer ("missing_direction_subspace_weights").
    # Neither engine may fall back to the raw vector or report an applied patch.
    from pipelines_v2.api import (
        AddDirectionPatch,
        CaptureSpec,
        DirectionSpec,
        GenerationSpec,
        LocalArtifactStore,
        PatchedGenerationSpec,
        ResidualInterventionSite,
        ResidualSite,
        SubspaceSpec,
        TokenPooling,
        TokenSelector,
    )
    from pipelines_v2.testing import make_toy_dataset

    dataset = make_toy_dataset()
    runner = LocalRunner(artifacts=LocalArtifactStore(tmp_path / "artifacts"))
    engine = ToyEngine(sequence_length=8)
    tokens = TokenSelector.full_sequence()
    capture = runner.run(
        CaptureSpec(
            engine=engine,
            dataset=dataset,
            sites=[ResidualSite(name="resid_full", site="resid_post", layers=[0], tokens=tokens)],
        )
    )
    subspace = runner.run(
        SubspaceSpec(
            feature=capture.feature("resid_full"), layers=[0], components=2, tokens=tokens, pooling=TokenPooling.mean()
        )
    )
    # No subspace on the DirectionSpec, so the result has a raw vector and no subspace_weights.
    direction = runner.run(
        DirectionSpec(
            feature=capture.feature("resid_full"),
            layers=[0],
            positive=dataset.labels("class").equals("positive"),
            negative=dataset.labels("class").equals("negative"),
            tokens=tokens,
            pooling=TokenPooling.mean(),
        )
    )

    def run_patch(**patch_fields: object) -> dict[str, object]:
        return runner.run(
            PatchedGenerationSpec(
                engine=engine,
                dataset=dataset,
                patch=AddDirectionPatch(
                    direction=direction,
                    write_site=ResidualInterventionSite(site="resid_post", layers=(0,)),
                    target_tokens=tokens,
                    **patch_fields,
                ),
                select_when=dataset.labels("class").equals("positive"),
                generation=GenerationSpec(enabled=True, max_tokens=2),
            )
        ).result()

    raw = run_patch()
    assert raw["summary"]["patched_count"] == 1
    assert raw["rows"][0]["patch_stats"]["0"]["delta_norm_raw"] > 0

    projected = run_patch(subspace=subspace)
    assert projected["summary"]["patched_count"] == 0
    assert projected["rows"][0]["status"] == "skipped"
    assert projected["rows"][0]["skip_reason"] == "direction has no subspace weights for write layer 0"
    assert "generated_text" not in projected["rows"][0]
