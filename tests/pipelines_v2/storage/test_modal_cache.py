from __future__ import annotations

import json
import subprocess
from pathlib import Path, PurePosixPath

import pytest

import pipelines_v2.storage.modal as modal_store_module
from pipelines_v2.core.types import TransferPolicy, TransferPolicyError
from pipelines_v2.storage import ModalVolumeStore

LABELS = json.dumps({"values": {f"k{index}": index % 2 for index in range(200)}}).encode()
LABELS_REMOTE = "artifacts/cap_1/labels/y.json"


class FakeModalVolumeGet:
    """Stand-in for `modal volume get`: it refuses an existing output path and writes in place."""

    def __init__(self, remote: dict[str, bytes]) -> None:
        self.remote = remote
        self.interruptions = 0
        self.commands: list[list[str]] = []

    def __call__(self, command: list[str], **kwargs: object) -> subprocess.CompletedProcess[str]:
        self.commands.append(command)
        remote_path, destination = command[4], Path(command[5])
        start = PurePosixPath(remote_path).parent
        for key in sorted(self.remote):
            if key != remote_path and not key.startswith(remote_path + "/"):
                continue
            relative = PurePosixPath(key).relative_to(start)
            output = destination / relative if destination.is_dir() else destination
            if output.exists():
                return self._result(1, f"Output path '{output}' already exists. Use --force to overwrite")
            output.parent.mkdir(parents=True, exist_ok=True)
            data = self.remote[key]
            if self.interruptions > 0:
                self.interruptions -= 1
                output.write_bytes(data[: len(data) // 2])
                return self._result(1, "StatusCode.UNAVAILABLE: connection reset")
            output.write_bytes(data)
        return self._result(0, "")

    @staticmethod
    def _result(returncode: int, stderr: str) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=(), returncode=returncode, stdout="", stderr=stderr)


@pytest.fixture
def modal_get(monkeypatch: pytest.MonkeyPatch) -> FakeModalVolumeGet:
    fake = FakeModalVolumeGet({LABELS_REMOTE: LABELS, "artifacts/cap_1/manifest.json": b"{}"})
    monkeypatch.setattr(modal_store_module.subprocess, "run", fake)
    monkeypatch.setattr(modal_store_module.time, "sleep", lambda seconds: None)
    return fake


def _store(tmp_path: Path, **kwargs: object) -> ModalVolumeStore:
    return ModalVolumeStore(name="vol", root="/data/artifacts", local_cache_root=tmp_path / "cache", **kwargs)


def _labels_ref() -> dict[str, object]:
    return {
        "store": "modal_volume",
        "name": "vol",
        "path": f"/data/{LABELS_REMOTE}",
        "format": "json",
        "bytes": len(LABELS),
    }


def _files(root: Path) -> list[str]:
    return sorted(str(path.relative_to(root)) for path in root.rglob("*") if path.is_file())


@pytest.mark.integration_remote_fake
def test_interrupted_ref_download_leaves_no_cache_entry_and_next_read_recovers(
    tmp_path: Path, modal_get: FakeModalVolumeGet
) -> None:
    store = _store(tmp_path)
    modal_get.interruptions = 3

    with pytest.raises(RuntimeError, match="after 3 attempt"):
        store.read_json_ref(_labels_ref())

    assert len(modal_get.commands) == 3
    assert not store.has_local_ref(_labels_ref())
    assert _files(tmp_path / "cache") == []

    assert store.read_json_ref(_labels_ref()) == json.loads(LABELS)
    assert store.has_local_ref(_labels_ref())
    assert _files(tmp_path / "cache") == [f"_refs/{LABELS_REMOTE}"]


@pytest.mark.integration_remote_fake
def test_ref_download_retry_starts_from_a_clean_temporary_path(
    tmp_path: Path, modal_get: FakeModalVolumeGet
) -> None:
    store = _store(tmp_path)
    modal_get.interruptions = 1

    assert store.read_json_ref(_labels_ref()) == json.loads(LABELS)

    assert len(modal_get.commands) == 2
    assert all(Path(command[5]).name.endswith(".partial") for command in modal_get.commands)
    assert _files(tmp_path / "cache") == [f"_refs/{LABELS_REMOTE}"]

    store.read_json_ref(_labels_ref())
    assert len(modal_get.commands) == 2


@pytest.mark.integration_remote_fake
@pytest.mark.parametrize("cache_path", [f"_refs/{LABELS_REMOTE}", "cap_1/labels/y.json"])
def test_cached_ref_with_wrong_size_is_not_local(
    tmp_path: Path, modal_get: FakeModalVolumeGet, cache_path: str
) -> None:
    store = _store(tmp_path, transfer_policy=TransferPolicy(max_download_bytes=len(LABELS)))
    cached = tmp_path / "cache" / cache_path
    cached.parent.mkdir(parents=True)
    cached.write_bytes(LABELS[: len(LABELS) // 2])

    assert not store.has_local_ref(_labels_ref())
    assert store.read_json_ref(_labels_ref()) == json.loads(LABELS)
    assert len(modal_get.commands) == 1
    assert (tmp_path / "cache" / "_refs" / LABELS_REMOTE).read_bytes() == LABELS

    strict = _store(tmp_path / "strict", transfer_policy=TransferPolicy(max_download_bytes=8))
    cached = tmp_path / "strict" / "cache" / cache_path
    cached.parent.mkdir(parents=True)
    cached.write_bytes(LABELS[: len(LABELS) // 2])
    with pytest.raises(TransferPolicyError):
        strict.read_json_ref(_labels_ref())
    cached.write_bytes(LABELS)
    assert strict.has_local_ref(_labels_ref())
    assert strict.read_json_ref(_labels_ref()) == json.loads(LABELS)
    assert len(modal_get.commands) == 1


@pytest.mark.unit
def test_tensor_backed_feature_ref_checks_the_metadata_size(tmp_path: Path) -> None:
    store = _store(tmp_path)
    metadata = tmp_path / "cache" / "cap_1" / "features" / "resid.metadata.json"
    metadata.parent.mkdir(parents=True)
    metadata.write_text("{}", encoding="utf-8")
    ref = {
        "store": "modal_volume",
        "name": "vol",
        "format": "residual_safetensors_v1",
        "path": "/data/artifacts/cap_1/features/resid.metadata.json",
        "metadata_path": "/data/artifacts/cap_1/features/resid.metadata.json",
        "tensor_path": "/data/artifacts/cap_1/features/feature_tensors.safetensors",
        "metadata_bytes": 2,
        "tensor_bytes": 4096,
        "bytes": 4098,
    }

    assert store.has_local_ref(ref)
    assert not store.has_local_ref({**ref, "metadata_bytes": 80, "bytes": 4176})


@pytest.mark.integration_remote_fake
def test_empty_cache_directory_is_not_a_localized_artifact(
    tmp_path: Path, modal_get: FakeModalVolumeGet
) -> None:
    store = _store(tmp_path)
    (tmp_path / "cache" / "cap_1").mkdir(parents=True)

    assert not store.has_local_artifact("cap_1")

    localized = store.localize("cap_1")

    assert localized == tmp_path / "cache" / "cap_1"
    assert _files(localized) == ["labels/y.json", "manifest.json"]
    assert store.has_local_artifact("cap_1")
    assert [path.name for path in (tmp_path / "cache").iterdir()] == ["cap_1"]

    store.localize("cap_1")
    assert len(modal_get.commands) == 1


@pytest.mark.integration_remote_fake
def test_interrupted_localize_leaves_no_artifact_directory(
    tmp_path: Path, modal_get: FakeModalVolumeGet
) -> None:
    store = _store(tmp_path)
    modal_get.interruptions = 3

    with pytest.raises(RuntimeError, match="after 3 attempt"):
        store.localize("cap_1")

    assert not store.has_local_artifact("cap_1")
    assert list((tmp_path / "cache").iterdir()) == []

    modal_get.interruptions = 1
    assert _files(store.localize("cap_1")) == ["labels/y.json", "manifest.json"]
    assert [path.name for path in (tmp_path / "cache").iterdir()] == ["cap_1"]
