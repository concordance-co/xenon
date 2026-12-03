"""Static model descriptions read from a checkpoint directory.

The atlas reads `config.json` and safetensors headers. It does not load
weights into a model and does not import torch. A weight preview reads one
tensor from disk through a memory map and reduces it to a small grid.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import struct

import numpy as np

_MAX_HEADER_BYTES = 256 * 1024 * 1024
_STACK = re.compile(r"^(?P<prefix>(?:.*\.)?(?:h|layers|layer|blocks|block))\.(?P<index>\d+)\.(?P<rest>.+)$")
_INDEX_SEGMENT = re.compile(r"(?<=\.)\d+(?=\.)")
_DTYPES = {
    "F64": np.dtype("<f8"), "F32": np.dtype("<f4"), "F16": np.dtype("<f2"), "BF16": np.dtype("<u2"),
    "I64": np.dtype("<i8"), "I32": np.dtype("<i4"), "I16": np.dtype("<i2"), "I8": np.dtype("i1"),
    "U8": np.dtype("u1"), "BOOL": np.dtype("?"),
}
# Families the live session can load. Detection there is structural; this
# list only labels entries in the model picker.
_GPT2_TYPES = {"gpt2"}
_SWIGLU_TYPES = {"qwen2", "qwen3", "llama", "mistral", "gemma", "gemma2", "phi3", "smollm", "smollm2"}
_MOE_TYPES = {"qwen3_moe", "qwen2_moe", "mixtral"}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    dtype: str
    shape: tuple[int, ...]
    file: Path | None = None
    start: int = 0
    end: int = 0

    @property
    def params(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64)) if self.shape else 1


def hub_cache_root() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"]).expanduser()
    home = os.environ.get("HF_HOME")
    return (Path(home).expanduser() if home else Path.home() / ".cache" / "huggingface") / "hub"


def model_roots() -> list[Path]:
    """Directories searched for checkpoints: the HF cache and `XENON_MODEL_DIRS`."""
    extra = [Path(p).expanduser() for p in os.environ.get("XENON_MODEL_DIRS", "").split(os.pathsep) if p.strip()]
    return [hub_cache_root(), *extra]


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} does not contain a JSON object")
    return value


def read_safetensors_header(path: Path) -> list[TensorInfo]:
    with path.open("rb") as handle:
        prefix = handle.read(8)
        if len(prefix) != 8:
            raise ValueError(f"{path.name} is not a safetensors file")
        (length,) = struct.unpack("<Q", prefix)
        if length > _MAX_HEADER_BYTES:
            raise ValueError(f"{path.name} has an implausible header size")
        header = json.loads(handle.read(length))
    base = 8 + length
    tensors = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        start, end = entry["data_offsets"]
        tensors.append(TensorInfo(name, entry["dtype"], tuple(int(d) for d in entry["shape"]), path, base + start, base + end))
    return tensors


def _weight_files(path: Path) -> tuple[list[Path], str]:
    """Return the safetensors files and their state: complete, partial, or none."""
    index = path / "model.safetensors.index.json"
    if index.is_file():
        names = sorted(set(_read_json(index).get("weight_map", {}).values()))
        files = [path / name for name in names]
    else:
        files = sorted(path.glob("*.safetensors"))
        single = path / "model.safetensors"
        if single in files or single.is_symlink():
            files = [single]
    present = [f for f in files if f.is_file()]
    if not files or not present:
        return [], "none"
    return present, "complete" if len(present) == len(files) else "partial"


def _text_config(config: dict) -> dict:
    nested = config.get("text_config")
    return {**config, **nested} if isinstance(nested, dict) else config


def _dims(config: dict) -> dict:
    c = _text_config(config)
    d_model = c.get("hidden_size") or c.get("n_embd") or c.get("d_model")
    heads = c.get("num_attention_heads") or c.get("n_head")
    d_mlp = c.get("intermediate_size") or c.get("n_inner") or (4 * d_model if d_model and c.get("model_type") == "gpt2" else None)
    dims = {
        "n_layers": c.get("num_hidden_layers") or c.get("n_layer"),
        "d_model": d_model,
        "n_heads": heads,
        "n_kv_heads": c.get("num_key_value_heads") or heads,
        "head_dim": c.get("head_dim") or (d_model // heads if d_model and heads else None),
        "d_mlp": d_mlp,
        "vocab": c.get("vocab_size"),
        "context": c.get("max_position_embeddings") or c.get("n_positions"),
        "activation": c.get("hidden_act") or c.get("activation_function"),
        "tied_embeddings": bool(c.get("tie_word_embeddings", c.get("model_type") == "gpt2")),
        "positions": "learned" if c.get("model_type") == "gpt2" else ("rotary" if "rope_theta" in c or "rope_parameters" in c or "rope_scaling" in c else None),
    }
    if c.get("num_experts"):
        dims["experts"] = c["num_experts"]
        dims["experts_per_token"] = c.get("num_experts_per_tok")
        dims["d_expert"] = c.get("moe_intermediate_size")
    if isinstance(c.get("layer_types"), list):
        dims["layer_types"] = c["layer_types"]
    return dims


def family_of(config: dict) -> str:
    model_type = _text_config(config).get("model_type") or config.get("model_type") or ""
    if model_type in _GPT2_TYPES:
        return "gpt2"
    if model_type in _MOE_TYPES:
        return "moe"
    if model_type in _SWIGLU_TYPES:
        return "swiglu"
    return "other"


def _group(rest: str) -> str:
    lowered = rest.lower()
    if "router" in lowered or re.search(r"(^|\.)mlp\.gate\.", lowered):
        return "router"
    if "attn" in lowered or "attention" in lowered:
        return "norm" if re.search(r"(layer_?norm|_layernorm|\.ln_|^ln_)", lowered) and "self_attn" not in lowered and ".attn." not in lowered else "attention"
    if any(key in lowered for key in ("mlp", "ffn", "feed_forward", "fc1", "fc2", "experts")):
        return "mlp"
    if "norm" in lowered or re.search(r"(^|\.)ln_", lowered):
        return "norm"
    return "other"


def _global_group(name: str) -> str:
    lowered = name.lower()
    if any(key in lowered for key in ("embed", "wte", "wpe")):
        return "embedding"
    if "lm_head" in lowered or lowered.endswith("unembed.weight"):
        return "head"
    if "norm" in lowered or "ln_f" in lowered:
        return "norm"
    return "other"


def _synthesize(config: dict) -> list[TensorInfo]:
    """Parameter shapes for a known family when the weights are absent."""
    d = _dims(config)
    family = family_of(config)
    L, D, V = d["n_layers"], d["d_model"], d["vocab"]
    if not (L and D and V) or family == "other":
        return []
    out: list[TensorInfo] = []
    add = lambda name, *shape: out.append(TensorInfo(name, "", tuple(int(s) for s in shape)))
    if family == "gpt2":
        add("wte.weight", V, D); add("wpe.weight", d["context"], D)
        for i in range(L):
            p = f"h.{i}."
            add(p + "ln_1.weight", D); add(p + "ln_1.bias", D)
            add(p + "attn.c_attn.weight", D, 3 * D); add(p + "attn.c_attn.bias", 3 * D)
            add(p + "attn.c_proj.weight", D, D); add(p + "attn.c_proj.bias", D)
            add(p + "ln_2.weight", D); add(p + "ln_2.bias", D)
            add(p + "mlp.c_fc.weight", D, d["d_mlp"]); add(p + "mlp.c_fc.bias", d["d_mlp"])
            add(p + "mlp.c_proj.weight", d["d_mlp"], D); add(p + "mlp.c_proj.bias", D)
        add("ln_f.weight", D); add("ln_f.bias", D)
        return out
    H, KV, hd, I = d["n_heads"], d["n_kv_heads"], d["head_dim"], d["d_mlp"]
    qwen3 = str(_text_config(config).get("model_type", "")).startswith("qwen3")
    add("model.embed_tokens.weight", V, D)
    for i in range(L):
        p = f"model.layers.{i}."
        add(p + "self_attn.q_proj.weight", H * hd, D); add(p + "self_attn.k_proj.weight", KV * hd, D)
        add(p + "self_attn.v_proj.weight", KV * hd, D); add(p + "self_attn.o_proj.weight", D, H * hd)
        if qwen3:
            add(p + "self_attn.q_norm.weight", hd); add(p + "self_attn.k_norm.weight", hd)
        if family == "moe":
            E, DE = d["experts"], d["d_expert"]
            add(p + "mlp.gate.weight", E, D)
            for e in range(E):
                q = p + f"mlp.experts.{e}."
                add(q + "gate_proj.weight", DE, D); add(q + "up_proj.weight", DE, D); add(q + "down_proj.weight", D, DE)
        else:
            add(p + "mlp.gate_proj.weight", I, D); add(p + "mlp.up_proj.weight", I, D); add(p + "mlp.down_proj.weight", D, I)
        add(p + "input_layernorm.weight", D); add(p + "post_attention_layernorm.weight", D)
    add("model.norm.weight", D)
    if not d["tied_embeddings"]:
        add("lm_head.weight", V, D)
    return out


def _tensors(path: Path, config: dict) -> tuple[list[TensorInfo], str, str]:
    files, state = _weight_files(path)
    tensors: list[TensorInfo] = []
    for file in files:
        tensors.extend(read_safetensors_header(file))
    if tensors and state == "complete":
        return tensors, state, "safetensors"
    synthesized = _synthesize(config)
    if synthesized:
        return synthesized, state, "config"
    return tensors, state, "safetensors" if tensors else "config"


def _component(rest: str, tensor: TensorInfo) -> tuple[str, dict]:
    collapsed = _INDEX_SEGMENT.sub("*", rest)
    return collapsed, {"group": _group(rest), "name": collapsed, "shape": list(tensor.shape),
                       "params": tensor.params, "dtype": tensor.dtype, "count": 1}


def describe_model(path: Path | str, *, model_id: str | None = None) -> dict:
    """Describe a checkpoint directory: dimensions, parameter counts, and layer structure."""
    path = Path(path)
    config = _read_json(path / "config.json")
    tensors, state, source = _tensors(path, config)

    stacks: dict[str, dict[int, list[tuple[str, TensorInfo]]]] = {}
    loose: list[TensorInfo] = []
    for tensor in tensors:
        match = _STACK.match(tensor.name)
        if match:
            stacks.setdefault(match["prefix"], {}).setdefault(int(match["index"]), []).append((match["rest"], tensor))
        else:
            loose.append(tensor)

    def stack_params(layers: dict) -> int:
        return sum(t.params for rows in layers.values() for _, t in rows)

    main_prefix = max(stacks, key=lambda k: stack_params(stacks[k]), default=None)
    totals = {"embedding": 0, "attention": 0, "mlp": 0, "router": 0, "norm": 0, "head": 0, "other": 0}
    stack = None
    if main_prefix is not None:
        signatures: list[list[dict]] = []
        index_of: dict[str, int] = {}
        layer_signature, layer_params = [], []
        for layer in sorted(stacks[main_prefix]):
            merged: dict[tuple, dict] = {}
            for rest, tensor in stacks[main_prefix][layer]:
                name, component = _component(rest, tensor)
                key = (name, tuple(tensor.shape))
                if key in merged:
                    merged[key]["count"] += 1
                    merged[key]["params"] += tensor.params
                else:
                    merged[key] = component
                totals[component["group"]] += tensor.params
            components = sorted(merged.values(), key=lambda c: (c["group"], c["name"]))
            fingerprint = json.dumps([[c["name"], c["shape"], c["count"]] for c in components])
            if fingerprint not in index_of:
                index_of[fingerprint] = len(signatures)
                signatures.append(components)
            layer_signature.append(index_of[fingerprint])
            layer_params.append(sum(c["params"] for c in components))
        stack = {"prefix": main_prefix, "count": len(layer_signature), "signatures": signatures,
                 "layers": layer_signature, "layer_params": layer_params}

    aux = []
    for prefix, layers in stacks.items():
        if prefix == main_prefix:
            continue
        params = stack_params(layers)
        aux.append({"prefix": prefix, "count": len(layers), "params": params})
        totals["other"] += params
    global_rows = []
    for tensor in loose:
        group = _global_group(tensor.name)
        totals[group] += tensor.params
        global_rows.append({"group": group, "name": tensor.name, "shape": list(tensor.shape),
                            "params": tensor.params, "dtype": tensor.dtype})
    global_rows.sort(key=lambda row: -row["params"])

    dims = _dims(config)
    if stack and not dims.get("n_layers"):
        dims["n_layers"] = stack["count"]
    text = _text_config(config)
    return {
        "id": model_id or path.name,
        "path": str(path),
        "model_type": text.get("model_type") or config.get("model_type"),
        "architectures": config.get("architectures") or [],
        "family": family_of(config),
        "dims": dims,
        "params": {"total": sum(totals.values()), **totals},
        "weights": state,
        "source": source,
        "stack": stack,
        "globals": global_rows[:64],
        "aux": sorted(aux, key=lambda row: -row["params"]),
        "dtype": text.get("torch_dtype") or text.get("dtype"),
    }


def _snapshot(repo: Path) -> Path | None:
    snapshots = repo / "snapshots"
    if not snapshots.is_dir():
        return None
    ref = repo / "refs" / "main"
    if ref.is_file():
        pinned = snapshots / ref.read_text().strip()
        if (pinned / "config.json").is_file():
            return pinned
    candidates = [p for p in snapshots.iterdir() if (p / "config.json").is_file()]
    return max(candidates, key=lambda p: p.stat().st_mtime, default=None)


def _entry(path: Path, model_id: str, revision: str | None) -> dict | None:
    try:
        config = _read_json(path / "config.json")
    except (OSError, ValueError):
        return None
    dims = _dims(config)
    if not dims["n_layers"] or not dims["d_model"]:
        return None
    files, state = _weight_files(path)
    family = family_of(config)
    size = sum(f.stat().st_size for f in files)
    if state != "complete":
        loadable, reason = False, "Weights are not on disk." if state == "none" else "Some weight shards are missing."
    elif family == "moe":
        loadable, reason = False, "Mixture-of-experts MLPs do not have a live adapter."
    elif family == "other":
        causal = any(name.endswith(("ForCausalLM", "LMHeadModel")) for name in config.get("architectures") or [])
        loadable = causal
        reason = ("Untested architecture. Loading succeeds when its blocks match a known layout." if causal
                  else "This architecture does not have a live adapter.")
    else:
        loadable, reason = True, None
    return {"id": model_id, "path": str(path), "revision": revision, "family": family,
            "model_type": _text_config(config).get("model_type") or config.get("model_type"),
            "dims": {k: dims[k] for k in ("n_layers", "d_model", "n_heads", "d_mlp", "vocab")},
            "weights": state, "size_bytes": size, "loadable": loadable, "reason": reason}


def discover_models() -> list[dict]:
    """List checkpoints with a readable `config.json` under the model roots."""
    found: dict[str, dict] = {}
    for root in model_roots():
        if not root.is_dir():
            continue
        for child in sorted(root.iterdir()):
            if child.name.startswith("models--"):
                snapshot = _snapshot(child)
                if snapshot is None:
                    continue
                entry = _entry(snapshot, child.name[len("models--"):].replace("--", "/"), snapshot.name)
            elif (child / "config.json").is_file():
                entry = _entry(child, child.name, None)
            else:
                continue
            if entry is not None:
                found.setdefault(entry["path"], entry)
    return sorted(found.values(), key=lambda e: (not e["loadable"], e["weights"] != "complete", e["size_bytes"] or float("inf"), e["id"]))


def resolve_model_path(value: str) -> Path:
    """Accept only a discovered checkpoint path or model id."""
    for entry in discover_models():
        if value in (entry["path"], entry["id"]):
            return Path(entry["path"])
    raise ValueError(f"Unknown model: {value}")


def _decode(raw: np.ndarray, dtype: str) -> np.ndarray:
    if dtype == "BF16":
        # bfloat16 is the upper half of a float32.
        return (raw.astype(np.uint32) << 16).view(np.float32)
    return raw.astype(np.float32)


def _edges(length: int, bins: int) -> np.ndarray:
    return np.unique(np.floor(np.linspace(0, length, min(bins, length) + 1)[:-1]).astype(np.int64))


def weight_preview(path: Path | str, tensor: str, *, max_side: int = 160, row_chunk_bytes: int = 64 * 1024 * 1024) -> dict:
    """Reduce one stored tensor to a root-mean-square grid plus summary statistics.

    Each grid cell is the RMS of a block of weights. Row and column norms are
    exact L2 norms, reduced to at most 512 bins by taking the bin mean.
    """
    path = Path(path)
    files, _ = _weight_files(path)
    info = next((t for file in files for t in read_safetensors_header(file) if t.name == tensor), None)
    if info is None:
        raise KeyError(tensor)
    if info.dtype not in _DTYPES:
        raise ValueError(f"Unsupported tensor dtype: {info.dtype}")
    storage = _DTYPES[info.dtype]
    rows = info.shape[0] if info.shape else 1
    cols = info.params // rows if rows else 0
    if rows == 0 or cols == 0:
        raise ValueError("Empty tensor")
    data = np.memmap(info.file, dtype=storage, mode="r", offset=info.start, shape=(rows, cols))
    row_edges, col_edges = _edges(rows, max_side), _edges(cols, max_side)
    grid = np.zeros((len(row_edges), len(col_edges)), dtype=np.float64)
    row_sq = np.zeros(rows, dtype=np.float64)
    col_sq = np.zeros(cols, dtype=np.float64)
    total = total_sq = 0.0
    low, high = np.inf, -np.inf
    step = max(1, row_chunk_bytes // max(1, cols * 4))
    row_bin = np.searchsorted(row_edges, np.arange(rows), side="right") - 1
    for start in range(0, rows, step):
        chunk = _decode(np.asarray(data[start:start + step]), info.dtype)
        finite = np.isfinite(chunk)
        if not finite.all():
            chunk = np.where(finite, chunk, 0.0)
        squared = chunk.astype(np.float64) ** 2
        total += float(chunk.sum(dtype=np.float64)); total_sq += float(squared.sum())
        low, high = min(low, float(chunk.min())), max(high, float(chunk.max()))
        row_sq[start:start + len(chunk)] = squared.sum(axis=1)
        col_sq += squared.sum(axis=0)
        reduced = np.add.reduceat(squared, col_edges, axis=1)
        np.add.at(grid, row_bin[start:start + len(chunk)], reduced)
    row_counts = np.diff(np.append(row_edges, rows))
    col_counts = np.diff(np.append(col_edges, cols))
    grid = np.sqrt(grid / (row_counts[:, None] * col_counts[None, :]))
    count = rows * cols
    mean = total / count

    def reduce_norms(squares: np.ndarray) -> list[float]:
        norms = np.sqrt(squares)
        edges = _edges(len(norms), 512)
        return (np.add.reduceat(norms, edges) / np.diff(np.append(edges, len(norms)))).astype(np.float32).tolist()

    return {
        "name": info.name, "shape": list(info.shape), "dtype": info.dtype, "params": info.params,
        "grid_shape": list(grid.shape), "grid": grid.astype(np.float32),
        "row_norms": reduce_norms(row_sq), "col_norms": reduce_norms(col_sq),
        "stats": {"mean": mean, "std": float(np.sqrt(max(total_sq / count - mean * mean, 0.0))),
                  "min": low, "max": high, "frobenius": float(np.sqrt(total_sq))},
    }
