from __future__ import annotations

import json
import sys
import types
from pathlib import Path

import pytest

from pipelines_v2.core.types import TransferPolicy, TransferPolicyError
from pipelines_v2.storage import ArtifactManifest, FileCatalog, LocalArtifactStore, ModalVolumeStore
from pipelines_v2.storage.composite import CompositeCatalog, preferred_workflow_metadata_catalog
from pipelines_v2.testing import ArtifactStoreContractSuite, CatalogContractSuite
from pipelines_v2.workflow.records import WorkflowRunRecord, WorkflowStepRecord


@pytest.mark.contract
@pytest.mark.unit
def test_local_artifact_store_satisfies_full_store_contract(tmp_path: Path) -> None:
    ArtifactStoreContractSuite(LocalArtifactStore).run_full_roundtrip(tmp_path)


@pytest.mark.contract
@pytest.mark.unit
def test_file_catalog_satisfies_workflow_index_contract(tmp_path: Path) -> None:
    CatalogContractSuite(FileCatalog).run_workflow_index_roundtrip(tmp_path)


@pytest.mark.unit
def test_local_artifact_store_rejects_absolute_and_parent_relative_writes(tmp_path: Path) -> None:
    store = LocalArtifactStore(tmp_path / "artifacts")
    store.make_artifact_dir("artifact")

    with pytest.raises(ValueError, match="outside artifact root"):
        store.write_json("artifact", "../escape.json", {"bad": True})

    with pytest.raises(ValueError, match="outside artifact root"):
        store.write_json("artifact", str(tmp_path / "outside.json"), {"bad": True})

    assert not (tmp_path / "escape.json").exists()
    assert not (tmp_path / "outside.json").exists()


@pytest.mark.contract
@pytest.mark.integration_remote_fake
def test_modal_volume_store_satisfies_local_mode_store_contract(tmp_path: Path) -> None:
    def _store_factory(root: Path) -> ModalVolumeStore:
        return ModalVolumeStore(
            name="xenon-contract",
            root=str(root),
            local_cache_root=tmp_path / "cache",
        )

    ArtifactStoreContractSuite(_store_factory).run_full_roundtrip(tmp_path)


@pytest.mark.unit
def test_modal_volume_store_transfer_policy_blocks_unknown_or_large_remote_downloads(tmp_path: Path) -> None:
    strict = ModalVolumeStore(
        name="xenon-contract",
        root=str(tmp_path / "remote-root"),
        transfer_policy=TransferPolicy(max_download_bytes=10),
    )
    with pytest.raises(TransferPolicyError, match="Cannot estimate transfer size"):
        strict.validate_transfer(bytes=None, label="unknown remote ref")
    with pytest.raises(TransferPolicyError, match="exceeds max_download_bytes=10"):
        strict.validate_transfer(bytes=11, label="large remote ref")

    permissive = ModalVolumeStore(
        name="xenon-contract",
        root=str(tmp_path / "remote-root"),
        transfer_policy=TransferPolicy(allow_large_transfer=True, max_download_bytes=1),
    )
    permissive.validate_transfer(bytes=None, label="unknown remote ref")
    permissive.validate_transfer(bytes=10_000, label="large remote ref")


@pytest.mark.contract
@pytest.mark.unit
def test_composite_catalog_satisfies_workflow_index_contract(tmp_path: Path) -> None:
    CatalogContractSuite(
        lambda root: CompositeCatalog(
            (
                FileCatalog(root / "primary"),
                FileCatalog(root / "secondary"),
            )
        )
    ).run_workflow_index_roundtrip(tmp_path)


@pytest.mark.unit
def test_composite_catalog_reads_artifacts_in_configured_order_and_prefers_file_metadata(tmp_path: Path) -> None:
    primary = FileCatalog(tmp_path / "primary")
    secondary = FileCatalog(tmp_path / "secondary")
    composite = CompositeCatalog((secondary, primary))
    assert preferred_workflow_metadata_catalog(composite) is secondary

    CatalogContractSuite(lambda root: primary).run_record_smoke(tmp_path / "primary_contract")
    manifest = primary.load_artifact("contract_artifact")
    assert manifest is not None
    secondary.record_artifact(ArtifactManifest.from_dict({**manifest.to_dict(), "artifact_kind": "secondary_hit"}))

    loaded = composite.load_artifact("contract_artifact")
    assert loaded is not None
    assert loaded.artifact_kind == "secondary_hit"


@pytest.mark.unit
def test_composite_catalog_deduplicates_workflow_runs_across_backends(tmp_path: Path) -> None:
    first = FileCatalog(tmp_path / "first")
    second = FileCatalog(tmp_path / "second")
    duplicate = WorkflowRunRecord(
        run_id="wr_duplicate",
        workflow_name="wf",
        workflow_hash="hash",
        workflow_spec_hash="spec",
        workflow_payload={"kind": "workflow", "steps": []},
        status="completed",
        started_at="2026-01-01T00:00:00+00:00",
    )
    newer = WorkflowRunRecord(
        run_id="wr_newer",
        workflow_name="wf",
        workflow_hash="hash",
        workflow_spec_hash="spec",
        workflow_payload={"kind": "workflow", "steps": []},
        status="completed",
        started_at="2026-01-01T00:00:01+00:00",
    )
    first.record_workflow_run(duplicate)
    second.record_workflow_run(duplicate)
    second.record_workflow_run(newer)

    composite = CompositeCatalog((first, second))
    rows = composite.list_workflow_runs(workflow_name="wf")

    assert [row.run_id for row in rows] == ["wr_duplicate"]

    first_empty = FileCatalog(tmp_path / "first_empty")
    fallback = CompositeCatalog((first_empty, second))
    fallback_rows = fallback.list_workflow_runs(workflow_name="wf")

    assert [row.run_id for row in fallback_rows] == ["wr_newer", "wr_duplicate"]


def _step_record(step_name: str, *, status: str = "running") -> WorkflowStepRecord:
    return WorkflowStepRecord(
        run_id="wr_steps",
        workflow_hash="hash",
        workflow_step_key=f"hash.{step_name}",
        step_name=step_name,
        step_index=0,
        runner="local",
        status=status,
        step_semantic_hash="semantic",
        step_spec_hash="spec",
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "step_name",
    ["probe/layer_12", "../escape", "../../workflow_runs/wr_steps", "/absolute", "..", ".", "a\\b", "50%", ".hidden"],
)
def test_file_catalog_keeps_unsafe_step_names_inside_the_run_directory(tmp_path: Path, step_name: str) -> None:
    catalog = FileCatalog(tmp_path / "catalog")

    catalog.record_workflow_step(_step_record(step_name))
    catalog.record_workflow_step(_step_record(step_name, status="completed"))

    steps_root = tmp_path / "catalog" / "workflow_steps" / "wr_steps"
    files = [path for path in tmp_path.rglob("*") if path.is_file()]
    assert [path.parent for path in files] == [steps_root]
    assert [(record.step_name, record.status) for record in catalog.list_workflow_steps("wr_steps")] == [
        (step_name, "completed")
    ]


@pytest.mark.unit
def test_file_catalog_gives_distinct_step_names_distinct_files(tmp_path: Path) -> None:
    catalog = FileCatalog(tmp_path / "catalog")
    names = ["a/b", "a%2Fb", "a_b", ".a", "%2Ea", "probe.layer-12"]

    for name in names:
        catalog.record_workflow_step(_step_record(name))

    assert sorted(record.step_name for record in catalog.list_workflow_steps("wr_steps")) == sorted(names)
    with pytest.raises(ValueError, match="step name"):
        catalog.record_workflow_step(_step_record(""))


@pytest.mark.unit
def test_file_catalog_reads_and_updates_existing_step_files_in_place(tmp_path: Path) -> None:
    catalog = FileCatalog(tmp_path / "catalog")
    steps_root = tmp_path / "catalog" / "workflow_steps" / "wr_steps"
    steps_root.mkdir(parents=True)
    names = ["capture", "probe_layer_12", "trait_formal.v2", "arm-warm12"]
    for name in names:
        (steps_root / f"{name}.json").write_text(json.dumps(_step_record(name).to_dict()), encoding="utf-8")

    assert sorted(record.step_name for record in catalog.list_workflow_steps("wr_steps")) == sorted(names)

    for name in names:
        catalog.record_workflow_step(_step_record(name, status="completed"))

    assert sorted(path.name for path in steps_root.iterdir()) == sorted(f"{name}.json" for name in names)
    assert {record.status for record in catalog.list_workflow_steps("wr_steps")} == {"completed"}


@pytest.mark.unit
def test_postgres_schema_adds_step_id_unique_constraint_before_tables_that_reference_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import pipelines_v2.storage.postgres as postgres_storage
    from pipelines_v2.data.sources import PostgresSource

    executed: list[str] = []

    class FakeCursor:
        def __enter__(self) -> "FakeCursor":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def execute(self, sql: str, params: object = None) -> None:
            executed.append(" ".join(sql.split()))

        def fetchone(self) -> None:
            return None

    class FakeConnection:
        def __enter__(self) -> "FakeConnection":
            return self

        def __exit__(self, *exc: object) -> None:
            return None

        def cursor(self) -> FakeCursor:
            return FakeCursor()

    monkeypatch.setitem(sys.modules, "psycopg", types.SimpleNamespace(connect=lambda url, **kwargs: FakeConnection()))
    monkeypatch.setattr(postgres_storage, "_SCHEMA_ENSURED_URLS", set())

    catalog = postgres_storage.PostgresCatalog(source=PostgresSource(url="postgresql://example/fresh"))
    assert catalog.load_artifact("missing") is None

    def position(fragment: str) -> int:
        matches = [index for index, sql in enumerate(executed) if fragment in sql]
        assert matches, fragment
        return matches[0]

    unique = position("ADD CONSTRAINT pipelines_v2_workflow_steps_workflow_step_id_key UNIQUE (workflow_step_id)")
    assert position("CREATE TABLE IF NOT EXISTS pipelines_v2_workflow_steps (") < unique
    references = [
        index for index, sql in enumerate(executed) if "REFERENCES pipelines_v2_workflow_steps (workflow_step_id)" in sql
    ]
    assert len(references) == 2 and all(unique < index for index in references)
    # Each constraint is added only if pg_constraint does not list it; a second bootstrap is a no-op.
    assert "IF NOT EXISTS ( SELECT 1 FROM pg_constraint" in executed[unique]
