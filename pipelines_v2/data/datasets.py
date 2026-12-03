"""Dataset, example, label, and case abstractions for the v2 API."""

from __future__ import annotations

import ast
import json
import logging
import math
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, time as time_of_day, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, ClassVar
from uuid import UUID

from pipelines_v2.core.types import RuntimeSecret, stable_hash
from pipelines_v2.data.images import ImageInput, execution_input_identity

Prompt = str | Sequence[Mapping[str, Any]]
logger = logging.getLogger(__name__)


def prompt_hash(prompt: Prompt) -> str:
    if isinstance(prompt, str):
        payload: Any = prompt
    else:
        payload = list(prompt)
    return stable_hash(payload)


@dataclass(frozen=True, slots=True)
class Example:
    """One model input plus its labels, metadata, and case memberships."""

    key: str
    prompt: Prompt
    prompt_hash: str | None = None
    labels: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)
    cases: Mapping[str, Any] = field(default_factory=dict)
    case_key: str | None = None
    images: tuple[ImageInput, ...] = field(default=(), metadata={"omit_if_default": True})

    def __post_init__(self) -> None:
        object.__setattr__(self, "images", tuple(self.images))
        if any(not isinstance(image, ImageInput) for image in self.images):
            raise TypeError("Example images must be prepared ImageInput records")
        if not str(self.key).strip():
            raise ValueError("Example key cannot be empty")
        if self.prompt_hash is None:
            object.__setattr__(self, "prompt_hash", prompt_hash(self.prompt))
        object.__setattr__(self, "key", str(self.key))
        normalized_cases = {str(name): value for name, value in dict(self.cases).items() if value is not None}
        if self.case_key is not None:
            normalized_case_key = str(self.case_key)
            existing = normalized_cases.get("case_key")
            if existing is not None and str(existing) != normalized_case_key:
                raise ValueError("Example case_key conflicts with cases['case_key']")
            normalized_cases["case_key"] = normalized_case_key
            object.__setattr__(self, "case_key", normalized_case_key)
        elif "case_key" in normalized_cases:
            object.__setattr__(self, "case_key", str(normalized_cases["case_key"]))
        object.__setattr__(self, "cases", normalized_cases)

    def to_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "prompt": self.prompt,
            "prompt_hash": self.prompt_hash,
            "labels": dict(self.labels),
            "metadata": dict(self.metadata),
            "cases": dict(self.cases),
            "case_key": self.case_key,
            **({"images": [image.to_dict() for image in self.images]} if self.images else {}),
        }

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "key": self.key,
            "prompt_hash": self.prompt_hash,
            "labels": dict(self.labels),
            "metadata": dict(self.metadata),
            "cases": dict(self.cases),
            "case_key": self.case_key,
            **({"images": [image.semantic_dict() for image in self.images],
                "execution_input_identity": execution_input_identity(self)} if self.images else {}),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Example":
        return cls(
            key=str(payload["key"]),
            prompt=_coerce_prompt(payload["prompt"], parse_chat_json=False),
            prompt_hash=str(payload["prompt_hash"]) if payload.get("prompt_hash") is not None else None,
            labels=dict(payload.get("labels", {})),
            metadata=dict(payload.get("metadata", {})),
            cases=dict(payload.get("cases", {})),
            case_key=str(payload["case_key"]) if payload.get("case_key") is not None else None,
            images=_image_inputs(payload.get("images"), str(payload["key"])),
        )


@dataclass(frozen=True, slots=True)
class LabelPredicate:
    """Filter over a label source, currently supporting equality tests only."""
    label_set: Any
    op: str
    value: Any

    kind: ClassVar[str] = "label_predicate"

    def matches(self, example_key: str, values: Mapping[str, Any] | None = None) -> bool:
        """Return whether the referenced example satisfies this predicate."""
        resolved = values if values is not None else self.label_set.resolve_values()
        actual = resolved[example_key]
        if self.op == "equals":
            return actual == self.value
        raise ValueError(f"Unsupported label predicate op: {self.op}")

    def resolve_example_keys(self) -> list[str]:
        """Materialize the matching example keys in the current runtime."""
        values = self.label_set.resolve_values()
        return [key for key in values if self.matches(key, values)]

    def runtime_secrets(self) -> tuple[RuntimeSecret, ...]:
        return self.label_set.runtime_secrets()

    def runtime_pip_packages(self) -> tuple[str, ...]:
        if hasattr(self.label_set, "runtime_pip_packages"):
            return tuple(self.label_set.runtime_pip_packages())
        return ()

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "label_set": self.label_set.semantic_dict() if hasattr(self.label_set, "semantic_dict") else self.label_set,
            "op": self.op,
            "value": self.value,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "LabelPredicate":
        from pipelines_v2.storage.artifacts import ArtifactLabelRef
        from pipelines_v2.workflow import StepLabelRef

        label_set_payload = payload["label_set"]
        if not isinstance(label_set_payload, Mapping):
            raise TypeError("LabelPredicate label_set payload must be a mapping")
        kind = label_set_payload.get("kind")
        if kind == ArtifactLabelRef.kind:
            label_ref: Any = ArtifactLabelRef.from_dict(label_set_payload)
        elif kind == StepLabelRef.kind:
            label_ref = StepLabelRef.from_dict(label_set_payload)
        else:
            label_ref = LabelSet.from_dict(label_set_payload)
        return cls(
            label_set=label_ref,
            op=str(payload["op"]),
            value=payload.get("value"),
        )


@dataclass(frozen=True, slots=True)
class LabelSet:
    """Reference to one named label column over a dataset."""

    name: str
    dataset: "Dataset"

    kind: ClassVar[str] = "label_set"

    def equals(self, value: Any) -> LabelPredicate:
        """Build a predicate selecting examples whose label equals ``value``."""
        return LabelPredicate(label_set=self, op="equals", value=value)

    def for_examples(self, example_keys: Iterable[str]) -> list[Any]:
        """Return label values in the same order as ``example_keys``."""
        values = self.resolve_values()
        return [values[key] for key in example_keys]

    @property
    def values(self) -> Mapping[str, Any]:
        """Return materialized example_key -> label mappings for local datasets."""
        if self.dataset.is_deferred:
            raise RuntimeError("Deferred label refs must be resolved in a runtime before reading values")
        return _label_values_from_dataset(self.dataset, self.name)

    def resolve_values(self) -> Mapping[str, Any]:
        """Resolve values even when the underlying dataset is deferred."""
        if self.dataset.is_deferred:
            return self.dataset.resolve_label_values(self.name)
        return _label_values_from_dataset(self.dataset, self.name)

    def resolve_example_keys(self) -> list[str]:
        """Return the example keys covered by this label ref."""
        return sorted(str(key) for key in self.resolve_values())

    def runtime_secrets(self) -> tuple[RuntimeSecret, ...]:
        return self.dataset.runtime_secrets()

    def runtime_pip_packages(self) -> tuple[str, ...]:
        return self.dataset.runtime_pip_packages()

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "dataset": self.dataset.semantic_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "LabelSet":
        return cls(
            name=str(payload["name"]),
            dataset=Dataset.from_dict(payload["dataset"]),
        )


@dataclass(frozen=True, slots=True)
class CaseSet:
    """Reference to one named case/grouping column over a dataset."""

    name: str
    dataset: "Dataset"

    kind: ClassVar[str] = "case_set"

    def for_examples(self, example_keys: Iterable[str]) -> list[str]:
        """Return case ids in the same order as ``example_keys``."""
        values = self.resolve_values()
        return [values[key] for key in example_keys]

    @property
    def values(self) -> Mapping[str, str]:
        """Return materialized example_key -> case_id mappings for local datasets."""
        if self.dataset.is_deferred:
            raise RuntimeError("Deferred case refs must be resolved in a runtime before reading values")
        return _case_values_from_dataset(self.dataset, self.name)

    def resolve_values(self) -> Mapping[str, str]:
        """Resolve case ids even when the underlying dataset is deferred."""
        dataset = self.dataset.resolve() if self.dataset.is_deferred else self.dataset
        return _case_values_from_dataset(dataset, self.name)

    def resolve_example_keys(self) -> list[str]:
        """Return the example keys covered by this case ref."""
        return sorted(str(key) for key in self.resolve_values())

    def runtime_secrets(self) -> tuple[RuntimeSecret, ...]:
        return self.dataset.runtime_secrets()

    def runtime_pip_packages(self) -> tuple[str, ...]:
        return self.dataset.runtime_pip_packages()

    def semantic_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "name": self.name,
            "dataset": self.dataset.semantic_dict(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CaseSet":
        return cls(
            name=str(payload["name"]),
            dataset=Dataset.from_dict(payload["dataset"]),
        )


@dataclass(frozen=True, slots=True)
class Dataset:
    """A collection of examples, either materialized locally or deferred to a source."""

    examples: tuple[Example, ...] = ()
    id: str | None = None
    name: str | None = None
    source: Mapping[str, Any] | None = None
    fetch: Mapping[str, Any] | None = None
    selection: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.source is not None and self.fetch is None:
            raise ValueError("Deferred datasets require fetch parameters")
        seen: set[str] = set()
        duplicates: set[str] = set()
        for example in self.examples:
            if example.key in seen:
                duplicates.add(example.key)
            seen.add(example.key)
        if duplicates:
            raise ValueError(f"Duplicate example keys: {sorted(duplicates)}")
        if self.source is not None:
            object.__setattr__(self, "source", dict(self.source))
            object.__setattr__(self, "fetch", dict(self.fetch or {}))
            object.__setattr__(self, "selection", dict(self.selection))
        if self.id is None:
            if self.is_deferred:
                object.__setattr__(
                    self,
                    "id",
                    stable_hash(
                        {
                            "source": dict(self.source or {}),
                            "fetch": dict(self.fetch or {}),
                            "selection": dict(self.selection),
                        }
                    )[:24],
                )
            else:
                object.__setattr__(self, "id", stable_hash([self._example_ref(e) for e in self.examples])[:24])

    @classmethod
    def from_examples(
        cls,
        examples: Iterable[Example],
        *,
        id: str | None = None,
        name: str | None = None,
    ) -> "Dataset":
        """Build a dataset from already materialized ``Example`` objects."""
        return cls(examples=tuple(examples), id=id, name=name)

    @classmethod
    def from_records(
        cls,
        records: Iterable[Mapping[str, Any]],
        *,
        prompt_column: str = "prompt",
        prompt_template: Any | None = None,
        example_key_column: str = "example_id",
        prompt_hash_column: str | None = None,
        images_column: str | None = None,
        label_columns: Sequence[str] = (),
        case_columns: Sequence[str] = (),
        case_key_column: str | None = None,
        metadata_columns: Sequence[str] = (),
        id: str | None = None,
        name: str | None = None,
    ) -> "Dataset":
        """Build a dataset by mapping record columns into examples, labels, and cases.

        Label, metadata, and case values are made JSON-safe here (see
        ``json_safe_record_value``). A label or metadata column that no record
        contains raises ``ValueError``. A column that only some records contain
        gives ``None`` for the other records and logs a warning.
        """
        records = list(records)
        _check_record_columns(records, label_columns=label_columns, metadata_columns=metadata_columns)
        examples: list[Example] = []
        for record in records:
            if images_column is not None and images_column not in record:
                raise ValueError(f"Missing image column {images_column!r} for row {record.get(example_key_column)!r}")
            prompt = _coerce_prompt(_format_record_prompt(record, prompt_column, prompt_template))
            row_key = record.get(example_key_column)
            labels = {
                column: json_safe_record_value(record.get(column), column=column, example_key=row_key)
                for column in label_columns
            }
            metadata = {
                column: json_safe_record_value(record.get(column), column=column, example_key=row_key)
                for column in metadata_columns
            }
            case_names = list(dict.fromkeys([*case_columns, *([case_key_column] if case_key_column else [])]))
            cases = {
                column: json_safe_record_value(record.get(column), column=column, example_key=row_key)
                for column in case_names
                if record.get(column) is not None
            }
            examples.append(
                Example(
                    key=str(record[example_key_column]),
                    prompt=prompt,
                    prompt_hash=(
                        str(record[prompt_hash_column])
                        if prompt_hash_column and record.get(prompt_hash_column) is not None
                        else None
                    ),
                    images=_image_inputs(record[images_column], str(record[example_key_column])) if images_column else (),
                    labels=labels,
                    metadata=metadata,
                    cases=cases,
                    case_key=(
                        str(record[case_key_column])
                        if case_key_column and record.get(case_key_column) is not None
                        else None
                    ),
                )
            )
        return cls.from_examples(examples, id=id, name=name)

    @classmethod
    def from_hf_dataset(
        cls,
        hf_dataset: Any,
        *,
        prompt_column: str = "prompt",
        prompt_template: Any | None = None,
        example_key_column: str = "example_id",
        prompt_hash_column: str | None = None,
        label_columns: Sequence[str] = (),
        case_columns: Sequence[str] = (),
        case_key_column: str | None = None,
        metadata_columns: Sequence[str] = (),
        index_column: str | None = None,
        index_prefix: str = "row",
        hash_columns: Mapping[str, str | Sequence[str]] | None = None,
        nested_record_column: str | None = None,
        nested_record_index_column: str | None = None,
        nested_record_field_paths: Mapping[str, str | Sequence[str]] | None = None,
        id: str | None = None,
        name: str | None = None,
    ) -> "Dataset":
        """Map an official ``datasets.Dataset`` object into v2 examples."""
        raw_records = hf_dataset.to_list() if hasattr(hf_dataset, "to_list") else [dict(row) for row in hf_dataset]
        if nested_record_column is not None:
            raw_records = _expand_nested_records(
                raw_records,
                nested_record_column=nested_record_column,
                nested_record_index_column=nested_record_index_column,
                nested_record_field_paths=nested_record_field_paths or {},
            )
        hash_specs = {
            str(output_column): _normalize_hash_source_columns(source_columns)
            for output_column, source_columns in dict(hash_columns or {}).items()
        }
        records = []
        for index, record in enumerate(raw_records):
            normalized = dict(record)
            if index_column is not None and normalized.get(index_column) is None:
                normalized[index_column] = f"{index_prefix}_{index:06d}"
            for output_column, source_columns in hash_specs.items():
                missing = [column for column in source_columns if column not in normalized]
                if missing:
                    raise KeyError(f"Cannot derive hash column {output_column!r}; missing source columns: {missing}")
                normalized[output_column] = stable_hash({column: normalized[column] for column in source_columns})[:24]
            records.append(normalized)
        return cls.from_records(
            records,
            prompt_column=prompt_column,
            prompt_template=prompt_template,
            example_key_column=example_key_column,
            prompt_hash_column=prompt_hash_column,
            label_columns=label_columns,
            case_columns=case_columns,
            case_key_column=case_key_column,
            metadata_columns=metadata_columns,
            id=id,
            name=name,
        )

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        prompt_column: str = "prompt",
        example_key_column: str = "example_id",
        prompt_hash_column: str | None = None,
        label_columns: Sequence[str] = (),
        case_columns: Sequence[str] = (),
        case_key_column: str | None = None,
        metadata_columns: Sequence[str] = (),
        id: str | None = None,
        name: str | None = None,
    ) -> "Dataset":
        """Load records from JSON and map them into examples."""
        with Path(path).open("r", encoding="utf-8") as f:
            payload = json.load(f)
        records = payload["examples"] if isinstance(payload, dict) and "examples" in payload else payload
        if not isinstance(records, list):
            raise ValueError("Dataset JSON must be a list or an object with an 'examples' list")
        return cls.from_records(
            records,
            prompt_column=prompt_column,
            example_key_column=example_key_column,
            prompt_hash_column=prompt_hash_column,
            label_columns=label_columns,
            case_columns=case_columns,
            case_key_column=case_key_column,
            metadata_columns=metadata_columns,
            id=id,
            name=name,
        )

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        *,
        prompt_column: str = "prompt",
        example_key_column: str = "example_id",
        prompt_hash_column: str | None = None,
        label_columns: Sequence[str] = (),
        case_columns: Sequence[str] = (),
        case_key_column: str | None = None,
        metadata_columns: Sequence[str] = (),
        id: str | None = None,
        name: str | None = None,
    ) -> "Dataset":
        """Load newline-delimited JSON records and map them into examples."""
        records: list[Mapping[str, Any]] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line_number, line in enumerate(f, start=1):
                text = line.strip()
                if not text:
                    continue
                payload = json.loads(text)
                if not isinstance(payload, Mapping):
                    raise ValueError(f"Dataset JSONL line {line_number} must be an object")
                records.append(payload)
        return cls.from_records(
            records,
            prompt_column=prompt_column,
            example_key_column=example_key_column,
            prompt_hash_column=prompt_hash_column,
            label_columns=label_columns,
            case_columns=case_columns,
            case_key_column=case_key_column,
            metadata_columns=metadata_columns,
            id=id,
            name=name,
        )

    @classmethod
    def from_parquet(
        cls,
        path: str | Path,
        *,
        prompt_column: str = "prompt",
        example_key_column: str = "example_id",
        prompt_hash_column: str | None = None,
        label_columns: Sequence[str] = (),
        case_columns: Sequence[str] = (),
        case_key_column: str | None = None,
        metadata_columns: Sequence[str] = (),
        id: str | None = None,
        name: str | None = None,
    ) -> "Dataset":
        """Load records from parquet and map them into examples."""
        import pyarrow.parquet as pq

        records = pq.read_table(path).to_pylist()
        return cls.from_records(
            records,
            prompt_column=prompt_column,
            example_key_column=example_key_column,
            prompt_hash_column=prompt_hash_column,
            label_columns=label_columns,
            case_columns=case_columns,
            case_key_column=case_key_column,
            metadata_columns=metadata_columns,
            id=id,
            name=name,
        )

    @classmethod
    def from_source(cls, *, source: Any, **kwargs: Any) -> "Dataset":
        """Build a dataset from a source, optionally deferring fetch to the runtime."""
        if not hasattr(source, "fetch_dataset"):
            raise TypeError("source must provide fetch_dataset(...)")
        defer = kwargs.pop("defer", None)
        if defer is None:
            defer = bool(getattr(source, "defer_to_runtime", False))
        if not defer:
            return source.fetch_dataset(**kwargs)
        if not hasattr(source, "identity"):
            raise TypeError("deferred sources must provide identity()")
        return cls(
            id=str(kwargs["id"]) if kwargs.get("id") is not None else None,
            name=str(kwargs["name"]) if kwargs.get("name") is not None else None,
            source=source.identity(),
            fetch=dict(kwargs),
        )

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "Dataset":
        """Deserialize either a materialized dataset or a deferred dataset ref."""
        if payload.get("source") is not None:
            return cls(
                examples=(),
                id=str(payload["id"]) if payload.get("id") is not None else None,
                name=str(payload["name"]) if payload.get("name") is not None else None,
                source=dict(payload["source"]),
                fetch=dict(payload.get("fetch", {})),
                selection=dict(payload.get("selection", {})),
            )
        examples_payload = payload.get("examples", ())
        if not isinstance(examples_payload, Sequence):
            raise TypeError("Dataset payload examples must be a sequence")
        return cls.from_examples(
            [Example.from_dict(example) for example in examples_payload],
            id=str(payload["id"]) if payload.get("id") is not None else None,
            name=str(payload["name"]) if payload.get("name") is not None else None,
        )

    @classmethod
    def from_postgres(cls, *, source: Any, **kwargs: Any) -> "Dataset":
        """Build a deferred Postgres dataset from a table or SQL query."""
        if getattr(source, "kind", None) != "postgres":
            raise TypeError("Dataset.from_postgres requires a PostgresSource")
        if bool(kwargs.get("table")) == bool(kwargs.get("sql")):
            raise ValueError("Dataset.from_postgres requires exactly one of table or sql")
        return cls.from_source(source=source, defer=True, **kwargs)

    @classmethod
    def from_huggingface(cls, *, source: Any, **kwargs: Any) -> "Dataset":
        """Build a deferred Hugging Face dataset from a dataset repo/config."""
        if getattr(source, "kind", None) != "huggingface":
            raise TypeError("Dataset.from_huggingface requires a HuggingFaceSource")
        return cls.from_source(source=source, defer=True, **kwargs)

    @classmethod
    def from_file(cls, path: str | Path, **kwargs: Any) -> "Dataset":
        """Load a dataset from a supported local file format."""
        suffix = Path(path).suffix.lower()
        if suffix == ".json":
            return cls.from_json(path, **kwargs)
        if suffix == ".jsonl":
            return cls.from_jsonl(path, **kwargs)
        if suffix == ".parquet":
            return cls.from_parquet(path, **kwargs)
        raise ValueError(f"Unsupported dataset file suffix: {suffix}")

    def select(self, *, limit: int | None = None, keys: Iterable[Any] | None = None) -> "Dataset":
        """Return a narrowed dataset while preserving deferred execution when applicable.

        ``keys`` are compared as strings. A key that matches no example raises
        ``KeyError``. A deferred dataset checks the keys against an earlier key
        selection here and against the fetched examples in ``resolve()``.
        """
        return self._select(limit=limit, keys=keys, require_all_keys=True)

    def _select(self, *, limit: int | None, keys: Iterable[Any] | None, require_all_keys: bool) -> "Dataset":
        if self.is_deferred:
            selection = dict(self.selection)
            if keys is not None:
                new_keys = [str(key) for key in keys]
                existing_keys = selection.get("keys")
                if existing_keys is not None:
                    if require_all_keys:
                        _require_known_keys(new_keys, {str(key) for key in existing_keys})
                    allowed = set(new_keys)
                    new_keys = [key for key in existing_keys if str(key) in allowed]
                selection["keys"] = new_keys
            if limit is not None:
                current_limit = selection.get("limit")
                selection["limit"] = min(int(current_limit), int(limit)) if current_limit is not None else int(limit)
            return Dataset(
                examples=(),
                id=stable_hash([self.id, selection])[:24],
                name=self.name,
                source=self.source,
                fetch=self.fetch,
                selection=selection,
            )
        selected = self.examples
        if keys is not None:
            allowed = {str(key) for key in keys}
            if require_all_keys:
                _require_known_keys(allowed, {example.key for example in selected})
            selected = tuple(example for example in selected if example.key in allowed)
        if limit is not None:
            selected = selected[:limit]
        return Dataset(examples=selected, id=stable_hash([self.id, [e.key for e in selected]])[:24], name=self.name)

    def labels(self, name: str) -> LabelSet:
        """Return a named label reference over this dataset."""
        if not self.is_deferred:
            _label_values_from_dataset(self, name)
        return LabelSet(name=name, dataset=self)

    def cases(self, name: str = "case_key") -> CaseSet:
        """Return a named case/group reference over this dataset."""
        if not self.is_deferred:
            _case_values_from_dataset(self, name)
        return CaseSet(name=name, dataset=self)

    def example_keys(self) -> list[str]:
        """Return known example keys for materialized datasets or explicit selections."""
        if self.is_deferred:
            keys = self.selection.get("keys")
            return [str(key) for key in keys] if isinstance(keys, list) else []
        return [example.key for example in self.examples]

    def resolve_example_keys(self) -> list[str]:
        """Return the example keys covered by this dataset in the current runtime."""
        if self.is_deferred:
            known = self.example_keys()
            if known:
                return known
            return self.resolve().example_keys()
        return self.example_keys()

    def coverage(self) -> dict[str, Any]:
        """Return manifest-friendly coverage information for this dataset."""
        if self.is_deferred:
            return {
                "dataset_id": self.id,
                "dataset_name": self.name,
                "materialized": False,
                "source": dict(self.source or {}),
                "selection": dict(self.selection),
                "example_count": None,
                "example_keys": self.example_keys(),
                "prompt_hashes": {},
            }
        return {
            "dataset_id": self.id,
            "dataset_name": self.name,
            "materialized": True,
            "example_count": len(self.examples),
            "example_keys": self.example_keys(),
            "prompt_hashes": {example.key: example.prompt_hash for example in self.examples},
            **({"execution_input_identities": {e.key: execution_input_identity(e) for e in self.examples}}
               if any(e.images for e in self.examples) else {}),
        }

    def semantic_dict(self) -> dict[str, Any]:
        if self.is_deferred:
            fetch = dict(self.fetch or {})
            fetch.pop("id", None)
            fetch.pop("name", None)
            return {
                "kind": "dataset",
                "mode": "deferred",
                "source": dict(self.source or {}),
                "fetch": fetch,
                "selection": dict(self.selection),
            }
        return {
            "kind": "dataset",
            "mode": "materialized",
            "examples": [example.semantic_dict() for example in self.examples],
        }

    def to_dict(self) -> dict[str, Any]:
        """Serialize the dataset into a JSON-safe payload."""
        if self.is_deferred:
            return {
                "id": self.id,
                "name": self.name,
                "source": dict(self.source or {}),
                "fetch": dict(self.fetch or {}),
                "selection": dict(self.selection),
            }
        return {
            "id": self.id,
            "name": self.name,
            "example_count": len(self.examples),
            "examples": [example.to_dict() for example in self.examples],
        }

    @property
    def is_deferred(self) -> bool:
        """Whether this dataset will be resolved later inside a runtime."""
        return self.source is not None and not self.examples

    def runtime_secrets(self) -> tuple[RuntimeSecret, ...]:
        """Return runtime secrets required to resolve a deferred dataset."""
        if not self.is_deferred:
            return ()
        from pipelines_v2.data.sources import source_from_dict

        source = source_from_dict(dict(self.source or {}))
        return source.runtime_secrets()

    def runtime_pip_packages(self) -> tuple[str, ...]:
        """Return Python packages required to resolve a deferred dataset."""
        if not self.is_deferred:
            return ()
        from pipelines_v2.data.sources import source_from_dict

        source = source_from_dict(dict(self.source or {}))
        if hasattr(source, "runtime_pip_packages"):
            return tuple(source.runtime_pip_packages())
        return ()

    def resolve(self) -> "Dataset":
        """Materialize a deferred dataset in the current runtime."""
        if not self.is_deferred:
            return self
        from pipelines_v2.data.sources import source_from_dict

        start = time.monotonic()
        logger.info("Resolving deferred dataset name=%s id=%s", self.name, self.id)
        source = source_from_dict(dict(self.source or {}))
        dataset = source.fetch_dataset(**dict(self.fetch or {}))
        logger.info(
            "Resolved deferred dataset name=%s id=%s examples=%s elapsed_s=%.2f",
            self.name,
            self.id,
            len(dataset.examples),
            time.monotonic() - start,
        )
        selection_keys = self.selection.get("keys")
        selection_limit = self.selection.get("limit")
        if selection_keys is not None or selection_limit is not None:
            # An execution shard fetches only its part of the rows. The other
            # selected keys belong to other shards.
            dataset = dataset._select(
                keys=selection_keys,
                limit=int(selection_limit) if selection_limit is not None else None,
                require_all_keys=(self.fetch or {}).get("execution_shard") is None,
            )
        if self.id is not None or self.name is not None:
            dataset = Dataset.from_examples(
                dataset.examples,
                id=self.id,
                name=self.name or dataset.name,
            )
        return dataset

    def resolve_label_values(self, name: str) -> Mapping[str, Any]:
        """Resolve one label column without materializing prompts when the source supports it."""
        if not self.is_deferred:
            return _label_values_from_dataset(self, name)
        from pipelines_v2.data.sources import source_from_dict

        source = source_from_dict(dict(self.source or {}))
        start = time.monotonic()
        if hasattr(source, "fetch_label_values"):
            logger.info("Resolving deferred label values name=%s dataset=%s id=%s", name, self.name, self.id)
            values = dict(source.fetch_label_values(label_name=name, **dict(self.fetch or {})))
            selection_keys = self.selection.get("keys")
            selection_limit = self.selection.get("limit")
            if selection_keys is not None:
                allowed = {str(key) for key in selection_keys}
                values = {key: value for key, value in values.items() if key in allowed}
            if selection_limit is not None:
                values = dict(list(values.items())[: int(selection_limit)])
            logger.info(
                "Resolved deferred label values name=%s dataset=%s count=%s elapsed_s=%.2f",
                name,
                self.name,
                len(values),
                time.monotonic() - start,
            )
            return values

        logger.info(
            "Deferred source lacks label-only fetch; resolving full dataset for label name=%s dataset=%s id=%s",
            name,
            self.name,
            self.id,
        )
        dataset = self.resolve()
        values = _label_values_from_dataset(dataset, name)
        logger.info(
            "Resolved deferred label values through full dataset name=%s dataset=%s count=%s elapsed_s=%.2f",
            name,
            self.name,
            len(values),
            time.monotonic() - start,
        )
        return values

    @staticmethod
    def _example_ref(example: Example) -> dict[str, Any]:
        return {
            "key": example.key,
            "prompt_hash": example.prompt_hash,
            "labels": dict(example.labels),
            "cases": dict(example.cases),
            "case_key": example.case_key,
            **({"execution_input_identity": execution_input_identity(example)} if example.images else {}),
        }



def _image_inputs(value: Any, row_key: str) -> tuple[ImageInput, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError(f"Image column for row {row_key!r} must be a list of prepared records or null")
    try:
        return tuple(ImageInput.from_dict(item) for item in value)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid prepared image record for row {row_key!r}: {exc}") from exc


def _coerce_prompt(value: Any, *, parse_chat_json: bool = True) -> Prompt:
    """Return a text prompt or a chat-message list.

    With ``parse_chat_json``, a string becomes a list only when it is JSON for a
    non-empty list of mappings that each have a ``role``. All other strings stay
    text. ``Example.from_dict`` disables the parse: ``to_dict`` writes a chat
    prompt as a list, so a serialized string is always a text prompt.
    """
    if isinstance(value, str):
        if parse_chat_json and value.lstrip().startswith("["):
            try:
                parsed = json.loads(value)
            except json.JSONDecodeError:
                return value
            if _is_chat_messages(parsed):
                return parsed
        return value
    if isinstance(value, list):
        return value
    raise TypeError(f"Unsupported prompt value type: {type(value).__name__}")


def _is_chat_messages(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(message, Mapping) and "role" in message for message in value)
    )


def json_safe_record_value(value: Any, *, column: str, example_key: Any) -> Any:
    """Convert one source record value to a JSON-safe value.

    ``str``, ``int``, ``bool``, ``None``, and finite ``float`` values pass through
    unchanged, also inside lists, tuples, and mappings. A ``Decimal`` becomes the
    ``float`` that prints as the same number, or a ``str`` when no ``float`` does.
    Dates, datetimes, and times become ISO 8601 strings; a datetime with a time
    zone is converted to UTC first. A ``UUID`` becomes a ``str``. NaN and
    infinity raise ``ValueError``. Other types pass through.
    """
    if value is None or isinstance(value, (str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise _non_finite_error(value, column=column, example_key=example_key)
        return value
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise _non_finite_error(value, column=column, example_key=example_key)
        as_float = float(value)
        if math.isfinite(as_float) and Decimal(repr(as_float)) == value:
            return as_float
        return str(value)
    if isinstance(value, datetime) and value.tzinfo is not None:
        # The session time zone must not change the stored value or its hash.
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, (date, time_of_day)):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, Mapping):
        return {
            key: json_safe_record_value(item, column=column, example_key=example_key)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return type(value)(
            json_safe_record_value(item, column=column, example_key=example_key) for item in value
        )
    return value


def _non_finite_error(value: Any, *, column: str, example_key: Any) -> ValueError:
    return ValueError(
        f"Column {column!r} of example {str(example_key)!r} holds the non-finite value {value!r}. "
        "Dataset values must be JSON-safe; replace NaN and infinity in the source (for example with NULL)."
    )


def _check_record_columns(
    records: Sequence[Mapping[str, Any]],
    *,
    label_columns: Sequence[str],
    metadata_columns: Sequence[str],
) -> None:
    if not records:
        return
    for role, columns in (("Label", label_columns), ("Metadata", metadata_columns)):
        for column in columns:
            present = sum(1 for record in records if column in record)
            if present == 0:
                available = sorted({str(name) for record in records[:100] for name in record})
                raise ValueError(
                    f"{role} column {column!r} is not in any record. Available columns: {available}"
                )
            if present < len(records):
                logger.warning(
                    "%s column %r is absent from %s of %s records; those examples get None",
                    role,
                    column,
                    len(records) - present,
                    len(records),
                )


def _require_known_keys(requested: Iterable[str], known: set[str]) -> None:
    missing = sorted(key for key in set(requested) if key not in known)
    if missing:
        shown = ", ".join(repr(key) for key in missing[:20])
        more = f" and {len(missing) - 20} more" if len(missing) > 20 else ""
        raise KeyError(f"Dataset.select keys match no example: {shown}{more}")


def _format_record_prompt(record: Mapping[str, Any], prompt_column: str, prompt_template: Any | None) -> Any:
    raw_prompt = record[prompt_column]
    if prompt_template is None:
        return raw_prompt
    values = {str(key): value for key, value in record.items()}
    values.setdefault("prompt", raw_prompt)
    return _format_prompt_template(prompt_template, values)


def _format_prompt_template(template: Any, values: Mapping[str, Any]) -> Any:
    if isinstance(template, str):
        return template.format_map(_MissingFormatValues(values))
    if isinstance(template, list):
        return [_format_prompt_template(item, values) for item in template]
    if isinstance(template, tuple):
        return [_format_prompt_template(item, values) for item in template]
    if isinstance(template, Mapping):
        return {
            str(key): _format_prompt_template(value, values)
            for key, value in template.items()
        }
    return template


class _MissingFormatValues(dict[str, Any]):
    def __missing__(self, key: str) -> str:
        raise KeyError(f"Prompt template references missing record column {key!r}") from None


def _normalize_hash_source_columns(value: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(value, str):
        columns = (value,)
    else:
        columns = tuple(str(column) for column in value)
    if not columns or any(not column.strip() for column in columns):
        raise ValueError("Hash source columns cannot be empty")
    return columns


def _expand_nested_records(
    raw_records: Sequence[Mapping[str, Any]],
    *,
    nested_record_column: str,
    nested_record_index_column: str | None,
    nested_record_field_paths: Mapping[str, str | Sequence[str]],
) -> list[dict[str, Any]]:
    expanded: list[dict[str, Any]] = []
    field_paths = {
        str(output_column): _normalize_field_path_options(paths)
        for output_column, paths in dict(nested_record_field_paths).items()
    }
    for parent_index, record in enumerate(raw_records):
        parent = dict(record)
        nested_items = _parse_nested_record_items(parent.get(nested_record_column))
        for item_index, item in enumerate(nested_items):
            normalized = dict(parent)
            if nested_record_index_column is not None:
                normalized[nested_record_index_column] = item_index
            for output_column, path_options in field_paths.items():
                normalized[output_column] = _first_path_value(item, path_options)
            normalized.setdefault("_parent_row_index", parent_index)
            expanded.append(normalized)
    return expanded


def _parse_nested_record_items(value: Any) -> list[Mapping[str, Any]]:
    if value is None:
        return []
    parsed = value
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = ast.literal_eval(text)
    if isinstance(parsed, Mapping):
        for key in ("criteria", "criterion", "rubric", "items", "annotations"):
            candidate = parsed.get(key)
            if isinstance(candidate, Sequence) and not isinstance(candidate, (str, bytes, bytearray)):
                parsed = candidate
                break
        else:
            values = list(parsed.values())
            if values and all(isinstance(item, Mapping) for item in values):
                parsed = values
    if not isinstance(parsed, Sequence) or isinstance(parsed, (str, bytes, bytearray)):
        raise ValueError(f"Nested record value must parse to a sequence of objects, got {type(parsed).__name__}")
    records: list[Mapping[str, Any]] = []
    for item in parsed:
        if not isinstance(item, Mapping):
            raise ValueError(f"Nested record item must be an object, got {type(item).__name__}")
        records.append(dict(item))
    return records


def _normalize_field_path_options(value: str | Sequence[str]) -> tuple[tuple[str, ...], ...]:
    raw_options = (value,) if isinstance(value, str) else tuple(str(item) for item in value)
    if not raw_options:
        raise ValueError("Nested record field paths cannot be empty")
    return tuple(tuple(part for part in option.split(".") if part) for option in raw_options)


def _first_path_value(record: Mapping[str, Any], path_options: Sequence[Sequence[str]]) -> Any:
    for path in path_options:
        value = _path_value(record, path)
        if value is not None:
            return value
    return None


def _path_value(record: Mapping[str, Any], path: Sequence[str]) -> Any:
    current: Any = record
    for part in path:
        if not isinstance(current, Mapping):
            return None
        if part in current:
            current = current[part]
            continue
        lower = {str(key).lower(): key for key in current}
        actual = lower.get(part.lower())
        if actual is None:
            return None
        current = current[actual]
    return current


def _label_values_from_dataset(dataset: Dataset, name: str) -> Mapping[str, Any]:
    missing = [example.key for example in dataset.examples if name not in example.labels]
    if missing:
        raise KeyError(f"Label {name!r} missing for examples: {missing[:5]}")
    return {example.key: example.labels[name] for example in dataset.examples}


def _case_values_from_dataset(dataset: Dataset, name: str) -> Mapping[str, str]:
    missing = [example.key for example in dataset.examples if example.cases.get(name) is None]
    if missing:
        raise KeyError(f"Case {name!r} missing for examples: {missing[:5]}")
    return {example.key: str(example.cases[name]) for example in dataset.examples}
