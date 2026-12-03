"""Modal volume artifact store."""

from __future__ import annotations

import json
import os
import posixpath
import shutil
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from safetensors.numpy import load_file, save_file

from pipelines_v2.core.types import TransferPolicy, TransferPolicyError
from pipelines_v2.storage.json import json_default
from pipelines_v2.storage.finalization import atomic_replace


_MODAL_VOLUME_GET_MAX_ATTEMPTS = 3
_MODAL_VOLUME_GET_TRANSIENT_MARKERS = (
    "deadline_exceeded",
    "deadline exceeded",
    "statuscode.unavailable",
    "statuscode.resource_exhausted",
    "temporarily unavailable",
    "connection reset",
    "connection aborted",
)


@dataclass(frozen=True, slots=True)
class ModalVolumeStore:
    """Artifact store backed by a Modal volume with optional local caching."""
    name: str
    root: str
    local_cache_root: Path | str | None = None
    transfer_policy: TransferPolicy = TransferPolicy()

    kind: str = "modal_volume"

    def __post_init__(self) -> None:
        if self.local_cache_root is not None:
            object.__setattr__(self, "local_cache_root", Path(self.local_cache_root))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "ModalVolumeStore":
        return cls(
            name=str(payload["name"]),
            root=str(payload["root"]),
            local_cache_root=payload.get("local_cache_root"),
            transfer_policy=TransferPolicy.from_dict(payload.get("transfer_policy")),
        )

    def identity(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "kind": self.kind,
            "name": self.name,
            "root": self.root,
        }
        if self.local_cache_root is not None:
            payload["local_cache_root"] = str(self.local_cache_root)
        payload["transfer_policy"] = self.transfer_policy.to_dict()
        return payload

    def make_artifact_dir(self, artifact_id: str) -> Path:
        path = Path(self.root) / artifact_id
        path.mkdir(parents=True, exist_ok=False)
        return path

    def ensure_artifact_dir(self, artifact_id: str) -> Path:
        path = Path(self.root) / artifact_id
        path.mkdir(parents=True, exist_ok=True)
        return path

    def verify_payload_integrity(self, payloads: list[dict[str, Any]]) -> None:
        """Verify in a bounded CPU worker; never download activation tensors."""
        import modal
        from pipelines_v2.storage.finalization import IntegrityError
        volume = modal.Volume.from_name(self.name)
        app = modal.App("xenon-artifact-integrity")
        mount = modal_volume_mount_path(self.root)
        @app.function(image=modal.Image.debian_slim(), volumes={mount: volume},
                      cpu=1, memory=256, timeout=60, max_containers=1, serialized=True)
        def verify(items):
            import hashlib
            from pathlib import Path
            for item in items:
                path = Path(item["path"])
                if not path.is_file() or path.stat().st_size != item["bytes"]:
                    return False
                digest = hashlib.sha256()
                with path.open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                if digest.hexdigest() != item["sha256"]:
                    return False
            return True
        with app.run():
            from pipelines_v2.runtime.deadlines import bounded_remote_call
            if not bounded_remote_call(verify, payloads, timeout_seconds=120):
                raise IntegrityError("Remote artifact payload integrity mismatch")

    def commit_visibility(self) -> None:
        import modal
        modal.Volume.from_name(self.name).commit()

    def writer_lock(self, key: str):
        from pipelines_v2.storage.leases import modal_writer_lock
        return modal_writer_lock(self, key)

    def has_local_artifact(self, artifact_id: str) -> bool:
        artifact_root = Path(self.root) / artifact_id
        if artifact_root.exists():
            return True
        return _has_entries(self._cache_root() / artifact_id)

    def write_safetensors(self, artifact_id: str, relative_path: str, tensors: dict[str, Any]) -> dict[str, Any]:
        path = self._resolve_inside_artifact(artifact_id, relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_replace(path, lambda temporary: save_file(tensors, str(temporary)))
        return {
            "store": self.kind,
            "name": self.name,
            "path": str(path),
            "format": "safetensors",
            "bytes": path.stat().st_size,
        }

    def write_json(self, artifact_id: str, relative_path: str, payload: Any) -> dict[str, Any]:
        path = self._resolve_inside_artifact(artifact_id, relative_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        def write(temporary):
            with temporary.open("w", encoding="utf-8") as stream:
                json.dump(payload, stream, sort_keys=True, indent=2, default=json_default)
        atomic_replace(path, write)
        return {
            "store": self.kind,
            "name": self.name,
            "path": str(path),
            "format": "json",
            "bytes": path.stat().st_size,
        }

    def has_local_ref(self, ref: dict[str, Any]) -> bool:
        return self._local_ref_path(ref) is not None

    def localize(self, artifact_id: str) -> Path:
        artifact_root = Path(self.root) / artifact_id
        if artifact_root.exists():
            return artifact_root

        target_root = self._cache_root() / artifact_id
        if _has_entries(target_root):
            return target_root

        target_root.parent.mkdir(parents=True, exist_ok=True)
        self._run_modal_volume_get(self._volume_relative_path(artifact_root), target_root.parent)
        return target_root

    def read_json_ref(self, ref: dict[str, Any]) -> Any:
        return self._read_json(self._localize_ref(ref, "json"))

    def read_safetensors_ref(self, ref: dict[str, Any]) -> dict[str, Any]:
        return load_file(str(self._localize_ref(ref, "safetensors")))

    def estimate_download_bytes(self, ref: dict[str, Any]) -> int | None:
        if "bytes" in ref and ref["bytes"] is not None:
            return int(ref["bytes"])
        path = Path(str(ref["path"]))
        if path.exists():
            return path.stat().st_size
        return None

    def validate_transfer(self, *, bytes: int | None, label: str) -> None:
        if bytes is None:
            if self.transfer_policy.allow_large_transfer:
                return
            raise TransferPolicyError(
                f"Cannot estimate transfer size for {label}. Set allow_large_transfer=True to override."
            )
        if self.transfer_policy.allow_large_transfer:
            return
        if bytes > self.transfer_policy.max_download_bytes:
            raise TransferPolicyError(
                f"Refusing remote transfer for {label}: estimated {bytes} bytes exceeds "
                f"max_download_bytes={self.transfer_policy.max_download_bytes}. "
                "Set allow_large_transfer=True to override."
            )

    def _resolve_inside_artifact(self, artifact_id: str, relative_path: str) -> Path:
        root = PurePosixPath(str(Path(self.root) / artifact_id))
        path = PurePosixPath(posixpath.normpath(str(root / relative_path)))
        if path.is_absolute() is False:
            path = PurePosixPath("/", str(path))
        if root != path and root not in path.parents:
            raise ValueError(f"Refusing to write outside artifact root: {relative_path!r}")
        return Path(str(path))

    def _cache_root(self) -> Path:
        if self.local_cache_root is not None:
            return Path(self.local_cache_root)
        return Path(tempfile.gettempdir()) / "pipelines_v2_modal_volume" / self.name

    def _volume_relative_path(self, path: Path) -> str:
        absolute = PurePosixPath(str(path))
        mount = PurePosixPath(modal_volume_mount_path(self.root))
        if absolute.is_absolute():
            try:
                return str(absolute.relative_to(mount))
            except ValueError as exc:
                raise ValueError(
                    f"Path {path!s} is not inside Modal mount root {mount!s} for store {self.name!r}"
                ) from exc
        return str(absolute)

    def _artifact_cache_path(self, path: Path) -> Path | None:
        absolute = PurePosixPath(str(path))
        root = PurePosixPath(str(self.root))
        if not absolute.is_absolute():
            return None
        try:
            relative = absolute.relative_to(root)
        except ValueError:
            return None
        return self._cache_root() / relative

    def _local_ref_path(self, ref: dict[str, Any]) -> Path | None:
        """Return a local copy of the ref. A cached copy must have the declared size."""
        path = Path(str(ref["path"]))
        if path.exists():
            return path
        expected = _declared_path_bytes(ref)
        artifact_cached = self._artifact_cache_path(path)
        if artifact_cached is not None and _is_complete_file(artifact_cached, expected):
            return artifact_cached
        ref_cached = self._cache_root() / "_refs" / self._volume_relative_path(path)
        if _is_complete_file(ref_cached, expected):
            return ref_cached
        return None

    def _localize_ref(self, ref: dict[str, Any], label: str) -> Path:
        local_path = self._local_ref_path(ref)
        if local_path is not None:
            return local_path
        remote_path = self._volume_relative_path(Path(str(ref["path"])))
        local_path = self._cache_root() / "_refs" / remote_path
        self.validate_transfer(
            bytes=self.estimate_download_bytes(ref),
            label=f"remote {label} ref {ref.get('path', '<unknown>')}",
        )
        self._run_modal_volume_get(remote_path, local_path)
        return local_path

    def _run_modal_volume_get(self, remote_path: str, destination: Path) -> None:
        """Download to a temporary sibling. Rename it into place only after success.

        `modal volume get` writes into its destination while it downloads. A direct
        download leaves a partial file that a later call cannot tell from a complete one.
        If `destination` is a directory, the remote entry goes inside it, as the CLI does.
        """
        destination.parent.mkdir(parents=True, exist_ok=True)
        into_directory = destination.is_dir()
        final = destination / PurePosixPath(remote_path).name if into_directory else destination
        staging = final.with_name(f".{final.name}.{uuid.uuid4().hex}.partial")
        downloaded = staging / final.name if into_directory else staging
        command = ["modal", "volume", "get", self.name, remote_path, str(staging)]
        try:
            for attempt in range(1, _MODAL_VOLUME_GET_MAX_ATTEMPTS + 1):
                _remove_path(staging)
                if into_directory:
                    staging.mkdir()
                result = subprocess.run(
                    command,
                    check=False,
                    capture_output=True,
                    text=True,
                )
                if result.returncode == 0:
                    if not downloaded.exists():
                        raise RuntimeError(
                            f"modal volume get wrote no output for {self.name!r}:{remote_path!r}"
                        )
                    if final.is_dir():
                        _remove_path(final)
                    os.replace(downloaded, final)
                    return
                stderr = result.stderr.strip()
                detail = stderr or result.stdout.strip()
                normalized = detail.lower()
                transient = any(
                    marker in normalized for marker in _MODAL_VOLUME_GET_TRANSIENT_MARKERS
                )
                if transient and attempt < _MODAL_VOLUME_GET_MAX_ATTEMPTS:
                    time.sleep(float(2 ** (attempt - 1)))
                    continue
                raise RuntimeError(
                    f"modal volume get failed for {self.name!r}:{remote_path!r} "
                    f"after {attempt} attempt(s): {detail}"
                )
        finally:
            _remove_path(staging)

    @staticmethod
    def _read_json(path: Path) -> Any:
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)


def _declared_path_bytes(ref: dict[str, Any]) -> int | None:
    """Return the declared size of `ref["path"]`, or None if the ref does not give it.

    A tensor-backed feature ref points `path` at its metadata file. Its `bytes`
    value is the metadata size plus the tensor size.
    """
    if "metadata_path" in ref or "tensor_path" in ref:
        if str(ref.get("metadata_path", ref["path"])) != str(ref["path"]):
            return None
        value = ref.get("metadata_bytes")
    else:
        value = ref.get("bytes")
    return int(value) if value is not None else None


def _is_complete_file(path: Path, expected_bytes: int | None) -> bool:
    if not path.is_file():
        return False
    return expected_bytes is None or path.stat().st_size == expected_bytes


def _has_entries(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


def _remove_path(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def modal_volume_mount_path(volume_root: str) -> str:
    path = PurePosixPath(volume_root)
    if path.is_absolute() and len(path.parts) > 1:
        return str(PurePosixPath("/", path.parts[1]))
    return "/data"
