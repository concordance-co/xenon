"""Model atlas and live model routes, exercised with a tiny random model."""
import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
fastapi = pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from pipelines_v2.dashboard.live_api import LiveSession, register_live_routes
from pipelines_v2.engine.native.live import LiveModel

pytestmark = pytest.mark.interp


class Tokenizer:
    all_special_ids = [31]
    eos_token_id = 31
    chat_template = None

    def encode(self, text, **kwargs):
        return [1 + (ord(c) % 29) for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(97 + (i % 26)) for i in ids)


@pytest.fixture
def client():
    torch.manual_seed(11)
    config = transformers.GPT2Config(vocab_size=32, n_positions=64, n_embd=16, n_layer=2, n_head=2, eos_token_id=31,
                                     bos_token_id=31, attn_pdrop=0, embd_pdrop=0, resid_pdrop=0)
    model = transformers.GPT2LMHeadModel(config).eval()
    model.config._attn_implementation = "eager"
    session = LiveSession()
    session.model = LiveModel(model, Tokenizer(), model_id="tiny")
    session.state = "ready"
    app = fastapi.FastAPI()
    register_live_routes(app, session)
    with TestClient(app) as test_client:
        test_client.session = session
        yield test_client


def _events(response):
    return [json.loads(line[6:]) for line in response.iter_lines() if line.startswith("data: ")]


def test_status_and_trace_round_trip(client):
    status = client.get("/api/live").json()
    assert status["state"] == "ready" and status["model"]["n_layers"] == 2 and status["memory"]["process_bytes"] > 0
    payload = client.post("/api/live/trace", json={"text": "hello"}).json()
    summary, info = payload["summary"], payload["info"]
    assert info["length"] == 5 and info["finish_reason"] == "prompt" and len(payload["scales"]) == 2
    assert len(summary["tokens"]) == 5 and len(summary["lens_ids"]) == 3 and len(summary["lens_ids"][0]) == 5
    assert all(str(i) in summary["vocabulary"] for row in summary["lens_ids"] for cell in row for i in cell)
    again = client.get(f"/api/live/traces/{info['trace_id']}").json()
    assert again["summary"]["resid_norm"] == summary["resid_norm"]


def test_binary_frame_matches_trace_and_neuron_series(client):
    trace_id = client.post("/api/live/trace", json={"text": "frames"}).json()["info"]["trace_id"]
    response = client.get(f"/api/live/traces/{trace_id}/frame", params={"token": 3})
    assert response.headers["x-shape"] == "2,64" and response.headers["x-dtype"] == "float16"
    frame = np.frombuffer(response.content, dtype=np.float16).reshape(2, 64)
    stored = client.session.model.get_trace(trace_id).mlp[:, 3]
    assert np.array_equal(frame, stored)
    series = client.get(f"/api/live/traces/{trace_id}/neurons", params={"keys": "1:5,0:9"}).json()["series"]
    assert series["1:5"][3] == pytest.approx(float(stored[1, 5]), abs=1e-3) and len(series["0:9"]) == 6
    attention = client.get(f"/api/live/traces/{trace_id}/attention", params={"layer": 1})
    assert attention.headers["x-shape"] == "2,6,6" and len(attention.content) == 72


def test_generation_stream_reports_tokens_watch_values_and_edits(client):
    body = {"text": "abc", "max_new_tokens": 4, "watch": ["1:5"], "edits": [{"layer": 1, "unit": 5, "mode": "replace", "value": 3.5}]}
    with client.stream("POST", "/api/live/generate", json=body) as response:
        events = _events(response)
    kinds = [e["type"] for e in events]
    assert kinds[0] == "start" and kinds[-1] == "end" and set(kinds[1:-1]) <= {"token"}
    tokens = [e for e in events if e["type"] == "token"]
    assert [e["index"] for e in tokens] == list(range(3, 3 + len(tokens)))
    assert all(e["watch"]["1:5"] == pytest.approx(3.5) for e in tokens)
    assert events[-1]["info"]["edits"] == [{"layer": 1, "unit": 5, "mode": "replace", "value": 3.5}]
    assert events[-1]["info"]["length"] == 3 + len(tokens) and len(events[-1]["scales"]) == 2
    trace_id = events[0]["info"]["trace_id"]
    series = client.get(f"/api/live/traces/{trace_id}/neurons", params={"keys": "1:5"}).json()["series"]["1:5"]
    assert series == pytest.approx([3.5] * (3 + len(tokens)))


def test_rankings_and_profile(client):
    trace_id = client.post("/api/live/trace", json={"text": "rank me"}).json()["info"]["trace_id"]
    for mode in ("active", "selective", "attribution"):
        result = client.get(f"/api/live/traces/{trace_id}/top", params={"positions": "2,3", "mode": mode, "k": 4}).json()
        assert result["mode"] == mode and len(result["neurons"]) == 4
    layer_only = client.get(f"/api/live/traces/{trace_id}/top", params={"positions": "2", "layer": 0}).json()
    assert {row["layer"] for row in layer_only["neurons"]} == {0}
    profile = client.get("/api/live/neuron", params={"layer": 1, "unit": 5, "k": 3}).json()
    assert len(profile["promotes"]) == 3 and profile["promotes"][0]["effect"] > 0 > profile["suppresses"][0]["effect"]


def test_errors_use_distinct_status_codes(client):
    assert client.get("/api/live/traces/missing").status_code == 404
    trace_id = client.post("/api/live/trace", json={"text": "edge"}).json()["info"]["trace_id"]
    assert client.get(f"/api/live/traces/{trace_id}/frame", params={"token": 99}).status_code == 422
    assert client.get(f"/api/live/traces/{trace_id}/neurons", params={"keys": "9:1"}).status_code == 422
    assert client.get(f"/api/live/traces/{trace_id}/neurons", params={"keys": "bad"}).status_code == 422
    assert client.post("/api/live/trace", json={"text": "x", "edits": [{"layer": 7, "unit": 0, "mode": "add", "value": 1}]}).status_code == 422
    assert client.post("/api/live/generate", json={"text": "x", "watch": ["7:0"]}).status_code == 422
    assert client.post("/api/live/load", json={"model": "/etc/passwd"}).status_code == 422
    assert client.post("/api/live/unload").json()["state"] == "idle"
    assert client.post("/api/live/trace", json={"text": "x"}).status_code == 409
    assert client.get("/api/live").json()["model"] is None


def test_model_routes_reject_paths_outside_the_library(client, tmp_path, monkeypatch):
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    monkeypatch.delenv("XENON_MODEL_DIRS", raising=False)
    assert client.get("/api/models").json()["models"] == []
    assert client.get("/api/models/describe", params={"model": str(tmp_path)}).status_code == 422
    assert client.get("/api/models/weight", params={"model": "/etc", "tensor": "x"}).status_code == 422
