import json
import struct

import numpy as np
import pytest

from pipelines_v2.engine.native import atlas

pytestmark = pytest.mark.unit


def _write_safetensors(path, tensors):
    """Write a minimal safetensors file from {name: (dtype_code, array)}."""
    header, blobs, offset = {}, [], 0
    for name, (code, array) in tensors.items():
        raw = array.tobytes()
        header[name] = {"dtype": code, "shape": list(array.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    encoded = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(encoded)) + encoded + b"".join(blobs))


def _gpt2_checkpoint(root, *, layers=2, d=8, vocab=16, weights=True):
    root.mkdir(parents=True)
    (root / "config.json").write_text(json.dumps({
        "model_type": "gpt2", "architectures": ["GPT2LMHeadModel"], "n_layer": layers, "n_embd": d, "n_head": 2,
        "n_positions": 32, "vocab_size": vocab, "activation_function": "gelu_new"}))
    if not weights:
        return root
    rng = np.random.default_rng(0)
    f32 = lambda *shape: ("F32", rng.standard_normal(shape).astype("<f4"))
    tensors = {"wte.weight": f32(vocab, d), "wpe.weight": f32(32, d), "ln_f.weight": f32(d), "ln_f.bias": f32(d)}
    for i in range(layers):
        p = f"h.{i}."
        tensors.update({p + "ln_1.weight": f32(d), p + "ln_1.bias": f32(d), p + "attn.c_attn.weight": f32(d, 3 * d),
                        p + "attn.c_attn.bias": f32(3 * d), p + "attn.c_proj.weight": f32(d, d), p + "attn.c_proj.bias": f32(d),
                        p + "ln_2.weight": f32(d), p + "ln_2.bias": f32(d), p + "mlp.c_fc.weight": f32(d, 4 * d),
                        p + "mlp.c_fc.bias": f32(4 * d), p + "mlp.c_proj.weight": f32(4 * d, d), p + "mlp.c_proj.bias": f32(d)})
    _write_safetensors(root / "model.safetensors", tensors)
    return root


def test_description_from_weights_matches_description_from_config(tmp_path):
    stored = atlas.describe_model(_gpt2_checkpoint(tmp_path / "stored"))
    synthesized = atlas.describe_model(_gpt2_checkpoint(tmp_path / "bare", weights=False))
    assert stored["source"] == "safetensors" and stored["weights"] == "complete"
    assert synthesized["source"] == "config" and synthesized["weights"] == "none"
    # The synthesized shapes for a known family give the same parameter accounting as the real header.
    assert stored["params"] == synthesized["params"]
    assert stored["family"] == "gpt2" and stored["dims"]["d_mlp"] == 32 and stored["dims"]["tied_embeddings"]
    stack = stored["stack"]
    assert stack["prefix"] == "h" and stack["count"] == 2 and stack["layers"] == [0, 0]
    groups = {c["name"]: c["group"] for c in stack["signatures"][0]}
    assert groups["attn.c_attn.weight"] == "attention" and groups["mlp.c_proj.weight"] == "mlp" and groups["ln_2.weight"] == "norm"
    assert sum(stack["layer_params"]) + sum(g["params"] for g in stored["globals"]) == stored["params"]["total"]


def test_expert_tensors_collapse_into_one_counted_component(tmp_path):
    root = tmp_path / "moe"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({
        "model_type": "qwen3_moe", "num_hidden_layers": 3, "hidden_size": 8, "num_attention_heads": 2,
        "num_key_value_heads": 1, "head_dim": 4, "intermediate_size": 24, "vocab_size": 16, "num_experts": 5,
        "num_experts_per_tok": 2, "moe_intermediate_size": 6, "rope_theta": 1e6}))
    described = atlas.describe_model(root)
    assert described["family"] == "moe" and described["dims"]["experts"] == 5
    components = {c["name"]: c for c in described["stack"]["signatures"][0]}
    assert components["mlp.experts.*.gate_proj.weight"]["count"] == 5
    assert components["mlp.experts.*.gate_proj.weight"]["params"] == 5 * 6 * 8
    assert components["mlp.gate.weight"]["group"] == "router"
    assert described["params"]["router"] == 3 * 5 * 8


def test_weight_preview_reduces_to_block_rms_and_decodes_bfloat16(tmp_path):
    root = tmp_path / "w"
    root.mkdir()
    (root / "config.json").write_text("{}")
    values = np.arange(48, dtype="<f4").reshape(6, 8) - 20.0
    # bfloat16 is the high half of a float32; these values are exact in both.
    half = (values.view("<u4") >> 16).astype("<u2")
    _write_safetensors(root / "model.safetensors", {"a.weight": ("F32", values), "b.weight": ("BF16", half)})
    for name in ("a.weight", "b.weight"):
        preview = atlas.weight_preview(root, name, max_side=4)
        assert preview["grid_shape"] == [4, 4] and preview["shape"] == [6, 8]
        expected = np.sqrt((values[:1, :2] ** 2).mean())
        assert preview["grid"][0, 0] == pytest.approx(expected, rel=1e-6)
        assert preview["stats"]["min"] == -20.0 and preview["stats"]["max"] == 27.0
        assert preview["stats"]["frobenius"] == pytest.approx(float(np.linalg.norm(values)), rel=1e-6)
        assert preview["row_norms"] == pytest.approx(np.linalg.norm(values, axis=1).tolist(), rel=1e-5)
        assert preview["col_norms"] == pytest.approx(np.linalg.norm(values, axis=0).tolist(), rel=1e-5)
    # A grid cell that covers several rows and columns is the RMS of the whole block.
    coarse = atlas.weight_preview(root, "a.weight", max_side=2)
    assert coarse["grid"][1, 1] == pytest.approx(np.sqrt((values[3:, 4:] ** 2).mean()), rel=1e-6)
    with pytest.raises(KeyError):
        atlas.weight_preview(root, "missing")


def test_discovery_reads_hub_layout_and_only_resolves_listed_models(tmp_path, monkeypatch):
    hub = tmp_path / "hub"
    snapshot = hub / "models--acme--tiny" / "snapshots" / "abc123"
    _gpt2_checkpoint(snapshot)
    _gpt2_checkpoint(hub / "models--acme--bare" / "snapshots" / "def456", weights=False)
    # A shard listed in the index but missing from disk is a partial checkpoint.
    partial = _gpt2_checkpoint(hub / "models--acme--partial" / "snapshots" / "ghi789")
    (partial / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "model.safetensors", "y": "missing.safetensors"}}))
    monkeypatch.setenv("HF_HUB_CACHE", str(hub))
    monkeypatch.delenv("XENON_MODEL_DIRS", raising=False)
    found = {entry["id"]: entry for entry in atlas.discover_models()}
    assert set(found) == {"acme/tiny", "acme/bare", "acme/partial"}
    assert found["acme/tiny"]["loadable"] and found["acme/tiny"]["revision"] == "abc123" and found["acme/tiny"]["size_bytes"] > 0
    assert not found["acme/bare"]["loadable"] and found["acme/bare"]["weights"] == "none"
    assert not found["acme/partial"]["loadable"] and found["acme/partial"]["weights"] == "partial"
    assert atlas.resolve_model_path("acme/tiny") == snapshot
    with pytest.raises(ValueError):
        atlas.resolve_model_path(str(tmp_path))
