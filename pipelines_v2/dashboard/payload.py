"""Strip embedded dataset examples from persisted workflow payloads.

A run record embeds every materialized dataset of its workflow. Real run
files reach hundreds of MB, and the dashboard only needs the examples for
the dataset and prompt previews. This module produces the stripped form:
each removed `examples` list becomes `[]`, and a sibling
`examples_stripped: {"count": N}` records how many examples were removed.

Two routes produce the same result:

- `strip_payload_examples` walks a parsed payload.
- `read_run_file_stripped` reads a run file through `mmap` and skips the
  bytes of each `examples` array, so the examples are never parsed. It relies
  on the layout the file catalog writes (`json.dump(..., indent=2)`): a raw
  newline cannot occur inside a JSON string, so the line that closes an array
  is the first line at the same indentation that starts with `]`. A file in
  any other layout is parsed in full and stripped in memory.
"""

from __future__ import annotations

import json
import mmap
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Mapping

STRIPPED_KEY = "examples_stripped"

# Files below this size are parsed in full. The scan pays off only when
# there is something large to skip.
_SCAN_MIN_BYTES = 262_144

_EXAMPLES_OPEN_RE = re.compile(rb'\n( +)"examples": \[\n')
_STEP_OPEN = b"\n      {"
_STEP_CLOSE = b"\n      }"
_STEP_NAME = b'\n        "name": '


@dataclass(slots=True)
class StripStats:
    """What was removed from one payload."""

    datasets: int = 0
    examples: int = 0
    count_known: bool = True

    def add(self, count: int | None) -> None:
        self.datasets += 1
        if count is None:
            self.count_known = False
        else:
            self.examples += int(count)

    def merge(self, other: "StripStats") -> None:
        self.datasets += other.datasets
        self.examples += other.examples
        self.count_known = self.count_known and other.count_known

    def to_dict(self) -> dict[str, Any] | None:
        if self.datasets == 0:
            return None
        return {
            "datasets": self.datasets,
            "examples": self.examples if self.count_known else None,
        }


def is_dataset_key(key: Any) -> bool:
    return isinstance(key, str) and (key == "dataset" or key.endswith("_dataset"))


def stats_from_payload(payload: Mapping[str, Any] | None) -> StripStats:
    """Count the stubs already present in a stripped payload."""
    stats = StripStats()

    def walk(value: Any) -> None:
        if isinstance(value, Mapping):
            stub = value.get(STRIPPED_KEY)
            if isinstance(stub, Mapping):
                count = stub.get("count")
                stats.add(int(count) if isinstance(count, int) else None)
            for child in value.values():
                walk(child)
        elif isinstance(value, (list, tuple)):
            for child in value:
                walk(child)

    walk(payload)
    return stats


def step_has_stripped_examples(step_payload: Mapping[str, Any] | None) -> bool:
    """True when a step payload contains at least one stripped dataset."""
    return stats_from_payload(step_payload).datasets > 0


def strip_payload_examples(
    payload: Mapping[str, Any],
    *,
    keep_steps: Collection[str] = (),
) -> tuple[dict[str, Any], StripStats]:
    """Return a copy of `payload` without embedded dataset examples.

    Only the containers on the path to a stripped dataset are copied. Steps
    named in `keep_steps` keep their examples. A dataset whose `examples` key
    is absent and which has no `source` (the Postgres light query removes the
    key) receives a stub with an unknown count.
    """
    stats = StripStats()
    out = dict(payload)
    steps = payload.get("steps")
    if not isinstance(steps, (list, tuple)):
        return out, stats
    keep = set(keep_steps)
    new_steps: list[Any] = []
    for step in steps:
        if not isinstance(step, Mapping) or str(step.get("name")) in keep:
            new_steps.append(step)
            continue
        new_steps.append(_strip_value(step, None, stats))
    out["steps"] = new_steps
    return out, stats


def _strip_value(value: Any, parent_key: Any, stats: StripStats) -> Any:
    if isinstance(value, Mapping):
        changed = False
        out: dict[str, Any] = {}
        for key, child in value.items():
            new_child = _strip_value(child, key, stats)
            if new_child is not child:
                changed = True
            out[key] = new_child
        if is_dataset_key(parent_key) and STRIPPED_KEY not in value:
            examples = value.get("examples")
            if isinstance(examples, (list, tuple)) and len(examples) > 0:
                out["examples"] = []
                out[STRIPPED_KEY] = {"count": len(examples)}
                stats.add(len(examples))
                changed = True
            elif "examples" not in value and value.get("source") is None and "id" in value:
                # Removed upstream (Postgres light query). The count is known
                # only when the dataset recorded it.
                count = value.get("example_count")
                count = int(count) if isinstance(count, int) and not isinstance(count, bool) else None
                if count != 0:
                    out["examples"] = []
                    out[STRIPPED_KEY] = {"count": count}
                    stats.add(count)
                    changed = True
        return out if changed else value
    if isinstance(value, (list, tuple)):
        new_items = [_strip_value(item, None, stats) for item in value]
        if any(new is not old for new, old in zip(new_items, value)):
            return new_items
        return value
    return value


def read_run_file_stripped(
    path: Path,
    *,
    keep_steps: Collection[str] = (),
) -> tuple[dict[str, Any], StripStats]:
    """Read one run record file and return it with a stripped workflow payload.

    Raises `OSError` when the file cannot be read and `ValueError` when it is
    not a JSON object.
    """
    keep = set(keep_steps)
    record: Any = None
    scan_stats = StripStats()
    with path.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        if size >= _SCAN_MIN_BYTES:
            with mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as view:
                scanned = _scan_without_examples(view, keep)
            if scanned is not None:
                text, scan_stats = scanned
                try:
                    record = json.loads(text)
                except ValueError:
                    record = None
                del text
                if record is not None and keep and _kept_step_was_stripped(record, keep):
                    # The scan attributed an array to the wrong step. Parse in full.
                    record = None
                if record is None:
                    scan_stats = StripStats()
        if record is None:
            handle.seek(0)
            record = json.load(handle)
    if not isinstance(record, dict):
        raise ValueError(f"run record is not a JSON object: {path}")
    payload = record.get("workflow_payload")
    if isinstance(payload, Mapping):
        # Catches every dataset the scan did not handle (other layouts,
        # single-line files) and leaves existing stubs untouched.
        stripped, stats = strip_payload_examples(payload, keep_steps=keep)
        record["workflow_payload"] = stripped
        scan_stats.merge(stats)
    return record, scan_stats


def _kept_step_was_stripped(record: Any, keep: set[str]) -> bool:
    payload = record.get("workflow_payload") if isinstance(record, Mapping) else None
    steps = payload.get("steps") if isinstance(payload, Mapping) else None
    if not isinstance(steps, list):
        return False
    return any(
        isinstance(step, Mapping) and str(step.get("name")) in keep and step_has_stripped_examples(step)
        for step in steps
    )


def _scan_without_examples(view: Any, keep: set[str]) -> tuple[bytes, StripStats] | None:
    """Return the file bytes with each dataset `examples` array replaced.

    Returns None when the layout is not the one the scan understands.
    """
    stats = StripStats()
    parts: list[bytes] = []
    last = 0
    position = 0
    step_names: dict[int, str | None] = {}
    while True:
        match = _EXAMPLES_OPEN_RE.search(view, position)
        if match is None:
            break
        indent = match.group(1)
        close_token = b"\n" + indent + b"]"
        close = view.find(close_token, match.end() - 1)
        if close < 0:
            return None
        end = close + len(close_token)
        position = end
        if len(indent) < 2 or not _parent_is_dataset(view, match.start(), len(indent) - 2):
            continue
        if keep and _enclosing_step_name(view, match.start(), step_names) in keep:
            continue
        element_token = b"\n" + indent + b"  {"
        count = 0
        cursor = match.end() - 1
        while True:
            cursor = view.find(element_token, cursor, close)
            if cursor < 0:
                break
            count += 1
            cursor += len(element_token)
        known = count if count > 0 else None
        stats.add(known)
        parts.append(view[last:match.start()])
        parts.append(
            b"\n" + indent + b'"examples": [],\n' + indent + b'"' + STRIPPED_KEY.encode() + b'": {"count": '
            + (str(known).encode() if known is not None else b"null")
            + b"}"
        )
        last = end
    if not parts:
        return None
    parts.append(view[last:])
    return b"".join(parts), stats


def _parent_is_dataset(view: Any, position: int, parent_indent: int) -> bool:
    """True when the object that holds `position` is stored under a dataset key."""
    prefix = b"\n" + b" " * parent_indent
    key_line = view.rfind(prefix + b'"', 0, position)
    if key_line < 0:
        return False
    for other in (b"{", b"}", b"[", b"]"):
        if view.rfind(prefix + other, key_line, position) > key_line:
            return False
    key_start = key_line + len(prefix) + 1
    key_end = view.find(b'"', key_start, key_start + 256)
    if key_end < 0:
        return False
    if view[key_end:key_end + 4] != b'": {':
        return False
    try:
        key = view[key_start:key_end].decode("utf-8")
    except UnicodeDecodeError:
        return False
    return is_dataset_key(key)


def _enclosing_step_name(view: Any, position: int, cache: dict[int, str | None]) -> str | None:
    """Return the name of the workflow step whose payload holds `position`."""
    step_start = view.rfind(_STEP_OPEN, 0, position)
    if step_start < 0:
        return None
    if step_start in cache:
        return cache[step_start]
    name: str | None = None
    name_line = view.rfind(_STEP_NAME, step_start, position)
    if name_line < 0:
        step_end = view.find(_STEP_CLOSE, position)
        name_line = view.find(_STEP_NAME, position, step_end if step_end >= 0 else len(view))
    if name_line >= 0:
        value_start = name_line + len(_STEP_NAME)
        line_end = view.find(b"\n", value_start)
        raw = view[value_start:line_end if line_end >= 0 else len(view)].rstrip()
        if raw.endswith(b","):
            raw = raw[:-1]
        try:
            parsed = json.loads(raw)
        except ValueError:
            parsed = None
        if isinstance(parsed, str):
            name = parsed
    cache[step_start] = name
    return name
