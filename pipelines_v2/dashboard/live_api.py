"""Model atlas and live model routes for the dashboard.

The atlas routes read checkpoint metadata from disk. The live routes hold one
loaded model in the server process. Heavy imports stay lazy: the atlas needs
numpy only, and the live session imports torch when a model loads.
"""
from __future__ import annotations

import gc
import json
import os
import threading
import time
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from pipelines_v2.engine.native import atlas

if TYPE_CHECKING:
    from fastapi import FastAPI


class LoadRequest(BaseModel):
    model: str
    device: Literal["auto", "cpu", "mps", "cuda"] = "auto"
    dtype: Literal["auto", "float32", "bfloat16", "float16"] = "auto"


class EditRequest(BaseModel):
    layer: int
    unit: int
    mode: Literal["replace", "scale", "add"]
    value: float


class TraceRequest(BaseModel):
    text: str = Field(min_length=1, max_length=200_000)
    chat: bool = False
    edits: list[EditRequest] = Field(default_factory=list)


class GenerateRequest(TraceRequest):
    max_new_tokens: int = Field(default=48, ge=1, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=5.0)
    seed: int | None = None
    watch: list[str] = Field(default_factory=list, max_length=128)


class LiveSession:
    """One loaded model per server process, loaded on a background thread."""

    def __init__(self) -> None:
        self.model: Any = None
        self.state = "idle"            # idle | loading | ready | error
        self.error: str | None = None
        self.target: dict | None = None
        self.started = 0.0
        self.load_seconds: float | None = None
        self.cancel = threading.Event()
        self._guard = threading.Lock()
        self._generation = 0

    def status(self) -> dict:
        import psutil
        memory = psutil.virtual_memory()
        payload: dict[str, Any] = {
            "state": self.state, "error": self.error, "target": self.target,
            "elapsed_seconds": round(time.time() - self.started, 1) if self.state == "loading" else None,
            "load_seconds": self.load_seconds,
            "model": self.model.describe() if self.model is not None else None,
            "memory": {"process_bytes": psutil.Process(os.getpid()).memory_info().rss,
                       "system_total_bytes": memory.total, "system_available_bytes": memory.available},
        }
        if self.model is not None and self.model.device.type == "mps":
            import torch
            payload["memory"]["device_bytes"] = int(torch.mps.current_allocated_memory())
        elif self.model is not None and self.model.device.type == "cuda":
            import torch
            payload["memory"]["device_bytes"] = int(torch.cuda.memory_allocated())
        return payload

    def _release(self) -> None:
        model, self.model = self.model, None
        if model is None:
            return
        device = model.device.type
        del model
        gc.collect()
        import torch
        if device == "mps":
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()

    def load(self, request: LoadRequest) -> dict:
        try:
            import torch  # noqa: F401
            import transformers  # noqa: F401
        except ImportError as exc:
            raise RuntimeError("Live models need torch and transformers. Run: uv sync --extra interp --extra modal") from exc
        path = atlas.resolve_model_path(request.model)
        entry = next(e for e in atlas.discover_models() if e["path"] == str(path))
        if entry["weights"] != "complete":
            raise ValueError(entry["reason"] or "Weights are not on disk.")
        with self._guard:
            if self.state == "loading":
                raise ValueError("A model is loading. Wait for it to finish.")
            self._generation += 1
            generation = self._generation
            self.cancel.set()
            self.state, self.error, self.started, self.load_seconds = "loading", None, time.time(), None
            self.target = {"id": entry["id"], "path": entry["path"], "size_bytes": entry["size_bytes"],
                           "device": request.device, "dtype": request.dtype}

        def work() -> None:
            from pipelines_v2.engine.native.live import load_live_model
            try:
                held = self.model
                if held is not None:
                    with held._lock:   # wait for a running generation to stop
                        self._release()
                model = load_live_model(path, model_id=entry["id"], device=request.device, dtype=request.dtype)
            except Exception as exc:  # noqa: BLE001 - reported to the client
                with self._guard:
                    if generation == self._generation:
                        self.state, self.error = "error", f"{type(exc).__name__}: {exc}"
                return
            with self._guard:
                if generation == self._generation:
                    self.model, self.state = model, "ready"
                    self.load_seconds = round(time.time() - self.started, 1)

        threading.Thread(target=work, name="xenon-live-load", daemon=True).start()
        return self.status()

    def unload(self) -> dict:
        with self._guard:
            if self.state == "loading":
                raise ValueError("A model is loading. Wait for it to finish.")
            self.cancel.set()
            held = self.model
            if held is not None:
                with held._lock:
                    self._release()
            self.state, self.error, self.target, self.load_seconds = "idle", None, None, None
        return self.status()

    def require(self):
        if self.model is None or self.state != "ready":
            raise LookupError("No model is loaded.")
        return self.model


@lru_cache(maxsize=32)
def _describe(path: str, model_id: str, _mtime: float) -> dict:
    return atlas.describe_model(path, model_id=model_id)


def register_live_routes(app: "FastAPI", session: LiveSession | None = None) -> LiveSession:
    from fastapi import HTTPException, Query
    from fastapi.responses import Response, StreamingResponse

    from pipelines_v2.engine.native.microscope import Neuron, NeuronEdit

    session = session or LiveSession()
    app.state.live_session = session

    def fail(exc: Exception) -> "HTTPException":
        if isinstance(exc, (KeyError, LookupError)) and not isinstance(exc, ValueError):
            status = 409 if isinstance(exc, LookupError) and not isinstance(exc, KeyError) else 404
            detail = str(exc.args[0]) if exc.args else "Not found"
            return HTTPException(status_code=status, detail=detail if status == 409 else f"Unknown: {detail}")
        if isinstance(exc, RuntimeError):
            return HTTPException(status_code=503, detail=str(exc))
        return HTTPException(status_code=422, detail=str(exc))

    def guarded(function):
        try:
            return function()
        except HTTPException:
            raise
        except (ValueError, KeyError, LookupError, RuntimeError, OSError) as exc:
            raise fail(exc) from exc

    def edits_of(rows: list[EditRequest]):
        return [NeuronEdit(Neuron(r.layer, r.unit), r.mode, r.value) for r in rows]

    def neurons_of(keys: list[str]):
        neurons = []
        for key in keys:
            layer, _, unit = key.partition(":")
            if not (layer.isdigit() and unit.isdigit()):
                raise ValueError(f"Neuron keys use layer:unit, got {key!r}")
            neurons.append(Neuron(int(layer), int(unit)))
        return neurons

    def trace_payload(live, trace) -> dict:
        return {"info": live.info(trace), "summary": live.summary(trace), "scales": live.layer_scale(trace)}

    # ----- atlas -------------------------------------------------------------

    @app.get("/api/models")
    def list_models() -> dict:
        return guarded(lambda: {"models": atlas.discover_models(), "roots": [str(r) for r in atlas.model_roots()]})

    @app.get("/api/models/describe")
    def describe_model(model: str = Query(...)) -> dict:
        def run():
            path = atlas.resolve_model_path(model)
            entry = next(e for e in atlas.discover_models() if e["path"] == str(path))
            return _describe(str(path), entry["id"], (path / "config.json").stat().st_mtime)
        return guarded(run)

    @app.get("/api/models/weight")
    def weight_preview(model: str = Query(...), tensor: str = Query(...), size: int = Query(default=128, ge=16, le=256)) -> dict:
        def run():
            preview = atlas.weight_preview(atlas.resolve_model_path(model), tensor, max_side=size)
            preview["grid"] = [[round(float(v), 6) for v in row] for row in preview["grid"]]
            return preview
        return guarded(run)

    # ----- live session --------------------------------------------------------

    @app.get("/api/live")
    def live_status() -> dict:
        return session.status()

    @app.post("/api/live/load")
    def live_load(request: LoadRequest) -> dict:
        return guarded(lambda: session.load(request))

    @app.post("/api/live/unload")
    def live_unload() -> dict:
        return guarded(session.unload)

    @app.post("/api/live/cancel")
    def live_cancel() -> dict:
        session.cancel.set()
        return {"ok": True}

    @app.post("/api/live/trace")
    def live_trace(request: TraceRequest) -> dict:
        def run():
            live = session.require()
            return trace_payload(live, live.trace(request.text, chat=request.chat, edits=edits_of(request.edits)))
        return guarded(run)

    @app.post("/api/live/generate")
    def live_generate(request: GenerateRequest):
        live = guarded(session.require)
        watch = guarded(lambda: [live._neuron(n) for n in neurons_of(request.watch)])
        edits = guarded(lambda: live._edits(edits_of(request.edits)))
        session.cancel.clear()

        def events():
            started = time.perf_counter()
            produced = 0
            try:
                for event in live.generate(request.text, max_new_tokens=request.max_new_tokens, chat=request.chat,
                                           edits=edits, temperature=request.temperature, seed=request.seed,
                                           cancel=session.cancel):
                    kind, trace = event[0], event[1]
                    if kind == "start":
                        payload = {"type": "start", "info": live.info(trace), "summary": live.summary(trace)}
                        started = time.perf_counter()
                    elif kind == "token":
                        index = event[2]
                        produced += 1
                        payload = {"type": "token", "index": index, "summary": live.summary(trace, index, index + 1),
                                   "watch": {n.key: round(float(trace.mlp[n.layer, index, n.unit]), 4) for n in watch}}
                    else:
                        seconds = time.perf_counter() - started
                        payload = {"type": "end", "info": live.info(trace), "scales": live.layer_scale(trace),
                                   "tokens_per_second": round(produced / seconds, 2) if seconds > 0 and produced else None}
                    yield f"data: {json.dumps(payload, separators=(',', ':'))}\n\n"
            except Exception as exc:  # noqa: BLE001 - the stream reports its own failure
                yield f"data: {json.dumps({'type': 'error', 'detail': str(exc)})}\n\n"

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/live/traces/{trace_id}")
    def live_trace_get(trace_id: str) -> dict:
        def run():
            live = session.require()
            return trace_payload(live, live.get_trace(trace_id))
        return guarded(run)

    @app.get("/api/live/traces/{trace_id}/frame")
    def live_frame(trace_id: str, token: int = Query(..., ge=0)):
        def run():
            live = session.require()
            frame = live.frame(live.get_trace(trace_id), token)
            return Response(content=frame.tobytes(), media_type="application/octet-stream",
                            headers={"X-Shape": f"{frame.shape[0]},{frame.shape[1]}", "X-Dtype": "float16",
                                     "Cache-Control": "private, max-age=3600"})
        return guarded(run)

    @app.get("/api/live/traces/{trace_id}/neurons")
    def live_neurons(trace_id: str, keys: str = Query(..., max_length=4000)) -> dict:
        def run():
            live = session.require()
            trace = live.get_trace(trace_id)
            return {"length": trace.length, "series": live.neuron_series(trace, neurons_of([k for k in keys.split(",") if k]))}
        return guarded(run)

    @app.get("/api/live/traces/{trace_id}/top")
    def live_top(trace_id: str, positions: str = Query(..., max_length=20_000),
                 mode: Literal["active", "selective", "attribution"] = "active",
                 k: int = Query(default=24, ge=1, le=200), layer: int | None = None, target: int | None = None) -> dict:
        def run():
            live = session.require()
            selected = [int(p) for p in positions.split(",") if p.strip()]
            return live.top_neurons(live.get_trace(trace_id), selected, mode=mode, k=k, layer=layer, target=target)
        return guarded(run)

    @app.get("/api/live/traces/{trace_id}/attention")
    def live_attention(trace_id: str, layer: int = Query(..., ge=0)):
        def run():
            live = session.require()
            trace = live.get_trace(trace_id)
            if trace.length > 512:
                raise ValueError("Attention is available for traces of at most 512 tokens.")
            weights = live.attention(trace, layer)
            return Response(content=weights.tobytes(), media_type="application/octet-stream",
                            headers={"X-Shape": ",".join(str(d) for d in weights.shape), "X-Dtype": "uint8"})
        return guarded(run)

    @app.get("/api/live/neuron")
    def live_neuron(layer: int = Query(..., ge=0), unit: int = Query(..., ge=0), k: int = Query(default=16, ge=1, le=64)) -> dict:
        def run():
            return session.require().neuron_profile(Neuron(layer, unit), k=k)
        return guarded(run)

    return session


__all__ = ["LiveSession", "register_live_routes"]
