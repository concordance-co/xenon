from __future__ import annotations

from pathlib import Path

import pytest

from pipelines_v2.core.types import SpecValidationError
from pipelines_v2.testing import WorkflowContractSuite
from pipelines_v2.workflow.specs import WorkflowStep


@pytest.mark.contract
@pytest.mark.integration_local
def test_workflow_orchestrator_satisfies_resume_and_reuse_contract(tmp_path: Path) -> None:
    WorkflowContractSuite().run_resume_and_reuse_contract(tmp_path)


@pytest.mark.contract
@pytest.mark.integration_local
def test_workflow_orchestrator_satisfies_failure_blocking_and_resume_contract(tmp_path: Path) -> None:
    WorkflowContractSuite().run_failure_blocks_downstream_contract(tmp_path)


@pytest.mark.contract
@pytest.mark.integration_local
def test_workflow_orchestrator_batches_compatible_ready_steps(tmp_path: Path) -> None:
    WorkflowContractSuite().run_ready_step_batching_contract(tmp_path)


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    ["capture", "probe_layer_12", "_private", "0_baseline", "trait_formal.v2", "arm-warm12", "A" * 200],
)
def test_workflow_step_accepts_file_safe_names(name: str) -> None:
    assert WorkflowStep(name=name, runner="local", spec=None).name == name


@pytest.mark.unit
@pytest.mark.parametrize(
    "name",
    ["probe/layer_12", "../escape", "..", ".hidden", "-flag", "a\\b", "two words", "capture\n", "étape", "A" * 201],
)
def test_workflow_step_rejects_names_that_are_not_file_safe(name: str) -> None:
    with pytest.raises(SpecValidationError, match="not a valid step name"):
        WorkflowStep(name=name, runner="local", spec=None)
