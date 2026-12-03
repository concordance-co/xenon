"""Interactive session over one loaded causal language model.

`LiveModel` runs a prompt through the model and records a `Trace`:

- every MLP neuron activation at every layer and token (the input of the MLP
  output projection: post-GELU for GPT-2, the SwiGLU product for Llama-style
  blocks),
- the residual stream norm before block 0 and after each block,
- the norm of each attention and MLP write,
- a logit lens: the final norm and unembedding applied to each residual state.

Generation extends the same trace one token at a time. Neuron edits apply to
the recorded quantity at every prompt and decode token, so a trace stores the
values that the model used.

The adapter is structural. It supports GPT-2 blocks and dense Llama-style
blocks with `gate_proj`, `up_proj`, and `down_proj`. This API is separate from
the serialized `NativeSite` workflow contract.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass, field
import math
import threading
import time
import uuid

import numpy as np

from .microscope import Neuron, NeuronEdit

LENS_TOP_K = 5
_F16_MAX = 65504.0


class LiveModelError(ValueError):
    """A request that the loaded model or trace cannot satisfy."""


class _StopForward(Exception):
    pass


@dataclass(frozen=True)
class _Adapter:
    family: str
    backbone: object
    blocks: tuple
    final_norm: object
    unembed: object

    def attention(self, block):
        return block.attn if self.family == "gpt2" else block.self_attn

    def mlp_out(self, block):
        return block.mlp.c_proj if self.family == "gpt2" else block.mlp.down_proj

    def out_weights(self, block):
        """MLP output weights as [d_model, d_mlp]."""
        weight = self.mlp_out(block).weight
        return weight.T if self.family == "gpt2" else weight


def _resolve_adapter(model) -> _Adapter:
    unembed = model.get_output_embeddings()
    if unembed is None:
        raise LiveModelError("The model has no output embedding. Load a causal language model.")
    seen, queue = set(), [getattr(model, "base_model", model), model]
    while queue:
        candidate = queue.pop(0)
        if candidate is None or id(candidate) in seen:
            continue
        seen.add(id(candidate))
        if hasattr(candidate, "h") and hasattr(candidate, "ln_f") and hasattr(candidate.h[0].mlp, "c_proj"):
            return _Adapter("gpt2", candidate, tuple(candidate.h), candidate.ln_f, unembed)
        if hasattr(candidate, "layers") and hasattr(candidate, "norm"):
            mlp = getattr(candidate.layers[0], "mlp", None)
            if hasattr(mlp, "experts"):
                raise LiveModelError("Mixture-of-experts MLPs do not have a live adapter.")
            if all(hasattr(mlp, name) for name in ("gate_proj", "up_proj", "down_proj")) and hasattr(candidate.layers[0], "self_attn"):
                return _Adapter("swiglu", candidate, tuple(candidate.layers), candidate.norm, unembed)
        queue.extend(getattr(candidate, name, None) for name in ("model", "language_model", "transformer", "decoder"))
    raise LiveModelError("Unsupported architecture. The live session needs GPT-2 blocks or dense gate/up/down MLP blocks.")


@dataclass
class Trace:
    """Activations for one token sequence. Arrays are valid up to `length`."""
    id: str
    ids: list
    n_prompt: int
    capacity: int
    mlp: np.ndarray            # [layers, capacity, d_mlp] float16
    resid_norm: np.ndarray     # [layers + 1, capacity]
    attn_norm: np.ndarray      # [layers, capacity]
    mlp_norm: np.ndarray       # [layers, capacity]
    lens_ids: np.ndarray       # [layers + 1, capacity, k]
    lens_probs: np.ndarray     # [layers + 1, capacity, k]
    lens_entropy: np.ndarray   # [layers + 1, capacity]
    text: str = ""
    chat: bool = False
    edits: tuple = ()
    length: int = 0
    finish_reason: str | None = None
    created: float = field(default_factory=time.time)

    @property
    def nbytes(self) -> int:
        return int(self.mlp[:, : self.length].nbytes)


class LiveModel:
    """One loaded model; scoped hooks; serialized model calls; no training."""

    def __init__(self, model, tokenizer, *, model_id: str = "model", trace_budget_bytes: int = 1 << 30,
                 max_traces: int = 6):
        import torch
        self.model = model.eval()
        self.model.requires_grad_(False)
        self.tokenizer = tokenizer
        self.model_id = model_id
        self.adapter = _resolve_adapter(model)
        config = model.config
        self.n_layers = len(self.adapter.blocks)
        out = self.adapter.out_weights(self.adapter.blocks[0])
        self.d_model, self.d_mlp = int(out.shape[0]), int(out.shape[1])
        self.vocab = int(self.adapter.unembed.weight.shape[0])
        self.n_heads = int(getattr(config, "num_attention_heads", None) or getattr(config, "n_head", 0))
        self.context = int(getattr(config, "max_position_embeddings", None) or getattr(config, "n_positions", 1024))
        self.device = next(model.parameters()).device
        self.dtype = next(model.parameters()).dtype
        self._centered_norm = isinstance(self.adapter.final_norm, torch.nn.LayerNorm)
        self.trace_budget_bytes = int(trace_budget_bytes)
        self.max_traces = int(max_traces)
        self._lock = threading.RLock()
        self._traces: OrderedDict[str, Trace] = OrderedDict()
        self._pieces: dict[int, str] = {}
        self._special = set(getattr(tokenizer, "all_special_ids", None) or [])
        eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
        if eos is None:
            eos = getattr(tokenizer, "eos_token_id", None)
        self._stops = {int(t) for t in (eos if isinstance(eos, (list, tuple)) else [eos]) if t is not None}

    # ----- description -----------------------------------------------------

    @property
    def max_tokens(self) -> int:
        """Longest trace that fits the context and the activation budget."""
        per_token = self.n_layers * self.d_mlp * 2
        return max(1, min(self.context, self.trace_budget_bytes // per_token, 4096))

    def describe(self) -> dict:
        return {"model_id": self.model_id, "family": self.adapter.family, "device": str(self.device),
                "dtype": str(self.dtype).replace("torch.", ""), "n_layers": self.n_layers, "d_model": self.d_model,
                "d_mlp": self.d_mlp, "n_heads": self.n_heads, "vocab": self.vocab, "context": self.context,
                "max_tokens": self.max_tokens, "chat_template": self.has_chat_template,
                "neuron_quantity": "post-GELU activation" if self.adapter.family == "gpt2" else "SwiGLU product"}

    @property
    def has_chat_template(self) -> bool:
        return bool(getattr(self.tokenizer, "chat_template", None))

    def piece(self, token_id: int) -> str:
        text = self._pieces.get(token_id)
        if text is None:
            text = self._pieces[token_id] = self.tokenizer.decode([token_id])
        return text

    def token(self, token_id: int) -> dict:
        return {"id": int(token_id), "text": self.piece(int(token_id)), "special": int(token_id) in self._special}

    # ----- validation ------------------------------------------------------

    def _neuron(self, neuron: Neuron) -> Neuron:
        if (type(neuron.layer) is not int or type(neuron.unit) is not int
                or not 0 <= neuron.layer < self.n_layers or not 0 <= neuron.unit < self.d_mlp):
            raise LiveModelError(f"Neuron {neuron.layer}:{neuron.unit} is outside the model")
        return neuron

    def _edits(self, edits) -> tuple:
        edits = tuple(edits or ())
        if len(edits) > 64:
            raise LiveModelError("Use at most 64 neuron edits")
        for edit in edits:
            self._neuron(edit.neuron)
        return edits

    def encode(self, text: str, *, chat: bool = False) -> tuple[list, bool]:
        if not isinstance(text, str) or not text:
            raise LiveModelError("Enter a prompt")
        applied = bool(chat and self.has_chat_template)
        if applied:
            try:
                text = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            except TypeError:
                text = self.tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
        ids = [int(i) for i in self.tokenizer.encode(text, add_special_tokens=not applied)]
        if not ids:
            raise LiveModelError("The prompt has no tokens")
        return ids, applied

    # ----- capture ---------------------------------------------------------

    def _new_trace(self, ids: list, capacity: int, *, text: str, chat: bool, edits: tuple) -> Trace:
        if capacity > self.max_tokens:
            raise LiveModelError(f"The sequence has {capacity} tokens. This model's live limit is {self.max_tokens}.")
        L = self.n_layers
        return Trace(
            id=uuid.uuid4().hex[:12], ids=list(ids), n_prompt=len(ids), capacity=capacity,
            mlp=np.empty((L, capacity, self.d_mlp), dtype=np.float16),
            resid_norm=np.zeros((L + 1, capacity), dtype=np.float32),
            attn_norm=np.zeros((L, capacity), dtype=np.float32),
            mlp_norm=np.zeros((L, capacity), dtype=np.float32),
            lens_ids=np.zeros((L + 1, capacity, LENS_TOP_K), dtype=np.int32),
            lens_probs=np.zeros((L + 1, capacity, LENS_TOP_K), dtype=np.float32),
            lens_entropy=np.zeros((L + 1, capacity), dtype=np.float32),
            text=text, chat=chat, edits=edits)

    @contextmanager
    def _hooks(self, edits: tuple, sink: dict | None):
        """Install edit hooks and, when `sink` is given, capture hooks.

        `sink` receives `mlp[layer]`, `attn[layer]`, `mlp_write[layer]`, and
        `resid[index]` tensors for the positions of the current forward call.
        """
        import torch
        handles = []
        by_layer: dict[int, list] = {}
        for edit in edits:
            by_layer.setdefault(edit.neuron.layer, []).append(edit)

        def first(output):
            return output[0] if isinstance(output, (tuple, list)) else output

        try:
            for layer, block in enumerate(self.adapter.blocks):
                layer_edits = by_layer.get(layer, ())
                if sink is None and not layer_edits:
                    continue

                def product_hook(module, args, layer=layer, layer_edits=layer_edits):
                    product = args[0]
                    if layer_edits:
                        product = product.clone()
                        for edit in layer_edits:
                            unit = edit.neuron.unit
                            if edit.mode == "replace":
                                product[..., unit] = edit.value
                            elif edit.mode == "scale":
                                product[..., unit] *= edit.value
                            else:
                                product[..., unit] += edit.value
                            if not torch.isfinite(product[..., unit]).all():
                                raise LiveModelError("An edit overflowed the model dtype. Use a smaller value.")
                    if sink is not None:
                        sink["mlp"][layer] = product[0].detach()
                    return (product, *args[1:]) if layer_edits else None

                handles.append(self.adapter.mlp_out(block).register_forward_pre_hook(product_hook))
                if sink is None:
                    continue
                handles.append(self.adapter.attention(block).register_forward_hook(
                    lambda module, args, output, layer=layer: sink["attn"].__setitem__(layer, first(output)[0].detach())))
                handles.append(block.mlp.register_forward_hook(
                    lambda module, args, output, layer=layer: sink["mlp_write"].__setitem__(layer, first(output)[0].detach())))
                handles.append(block.register_forward_hook(
                    lambda module, args, output, layer=layer: sink["resid"].__setitem__(layer + 1, first(output)[0].detach())))
            if sink is not None:
                def embed_hook(module, args, kwargs):
                    state = args[0] if args else kwargs.get("hidden_states")
                    sink["resid"][0] = state[0].detach()
                handles.append(self.adapter.blocks[0].register_forward_pre_hook(embed_hook, with_kwargs=True))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def _lens(self, states):
        """Apply the final norm and unembedding to residual states [rows, d_model].

        Returns top-k ids, top-k probabilities, entropy in nats per row, and
        the float32 logits of the last row on the CPU.
        """
        import torch
        rows = states.shape[0]
        k = min(LENS_TOP_K, self.vocab)
        step = max(1, (384 << 20) // (self.vocab * 4))
        packed, last = [], None
        for start in range(0, rows, step):
            logits = self.adapter.unembed(self.adapter.final_norm(states[start:start + step])).float()
            log_probs = torch.log_softmax(logits, dim=-1)
            probs = log_probs.exp()
            best = probs.topk(k, dim=-1)
            entropy = -(probs * log_probs).sum(-1, keepdim=True)
            packed.append(torch.cat([best.indices.float(), best.values, entropy], dim=-1))
            last = logits[-1]
        packed = torch.cat(packed).cpu().numpy()
        return packed[:, :k].astype(np.int32), packed[:, k:2 * k], packed[:, 2 * k], last.cpu()

    def _forward(self, trace: Trace, new_ids: list, cache):
        """Run `new_ids` through the model, append their captures, and return (next-token logits, cache)."""
        import torch
        start, count = trace.length, len(new_ids)
        sink = {"mlp": {}, "attn": {}, "mlp_write": {}, "resid": {}}
        tensor = torch.tensor([new_ids], device=self.device)
        with self._hooks(trace.edits, sink):
            out = self.adapter.backbone(input_ids=tensor, past_key_values=cache, use_cache=True, return_dict=True)
        span = slice(start, start + count)
        L = self.n_layers
        # Stack on the device and copy once per quantity. Each device-to-host
        # copy forces a synchronization, which dominates single-token steps.
        product = torch.stack([sink["mlp"][layer] for layer in range(L)])
        trace.mlp[:, span] = product.float().clamp(-_F16_MAX, _F16_MAX).to(torch.float16).cpu().numpy()
        states = torch.stack([sink["resid"][index] for index in range(L + 1)])  # [L + 1, count, d_model]
        norms = torch.cat([
            states.float().norm(dim=-1),
            torch.stack([sink["attn"][layer] for layer in range(L)]).float().norm(dim=-1),
            torch.stack([sink["mlp_write"][layer] for layer in range(L)]).float().norm(dim=-1),
        ]).cpu().numpy()
        trace.resid_norm[:, span] = norms[: L + 1]
        trace.attn_norm[:, span] = norms[L + 1: 2 * L + 1]
        trace.mlp_norm[:, span] = norms[2 * L + 1:]
        ids, probs, entropy, logits = self._lens(states.reshape(-1, self.d_model))
        k = ids.shape[-1]
        trace.lens_ids[:, span, :k] = ids.reshape(L + 1, count, k)
        trace.lens_probs[:, span, :k] = probs.reshape(L + 1, count, k)
        trace.lens_entropy[:, span] = entropy.reshape(L + 1, count)
        if not torch.isfinite(logits).all():
            raise LiveModelError("The model produced nonfinite logits")
        trace.length = start + count
        return logits, out.past_key_values

    def _remember(self, trace: Trace) -> None:
        self._traces[trace.id] = trace
        self._traces.move_to_end(trace.id)
        while len(self._traces) > self.max_traces or (
                len(self._traces) > 1 and sum(t.nbytes for t in self._traces.values()) > self.trace_budget_bytes * 2):
            self._traces.popitem(last=False)

    def get_trace(self, trace_id: str) -> Trace:
        trace = self._traces.get(trace_id)
        if trace is None:
            raise KeyError(trace_id)
        return trace

    def trace(self, text: str, *, chat: bool = False, edits=()) -> Trace:
        """Run one prompt and record its activations."""
        import torch
        edits = self._edits(edits)
        ids, applied = self.encode(text, chat=chat)
        with self._lock, torch.inference_mode():
            trace = self._new_trace(ids, len(ids), text=text, chat=applied, edits=edits)
            self._forward(trace, ids, None)
            trace.finish_reason = "prompt"
            self._remember(trace)
        return trace

    def generate(self, text: str, *, max_new_tokens: int = 48, chat: bool = False, edits=(),
                 temperature: float = 0.0, seed: int | None = None, cancel: threading.Event | None = None):
        """Yield `("start", trace)`, then `("token", trace, index)` per new token, then `("end", trace)`.

        Decoding is greedy when `temperature` is 0. Each generated token is run
        through the model before its event, so its activations are in the trace.
        """
        import torch
        if type(max_new_tokens) is not int or not 1 <= max_new_tokens <= 1024:
            raise LiveModelError("Generate 1–1024 tokens")
        if not (isinstance(temperature, (int, float)) and math.isfinite(temperature) and 0 <= temperature <= 5):
            raise LiveModelError("Temperature must be between 0 and 5")
        edits = self._edits(edits)
        ids, applied = self.encode(text, chat=chat)
        capacity = min(len(ids) + max_new_tokens, self.max_tokens)
        if capacity <= len(ids):
            raise LiveModelError(f"The prompt has {len(ids)} tokens. This model's live limit is {self.max_tokens}.")
        generator = torch.Generator().manual_seed(int(seed)) if seed is not None else None
        with self._lock, torch.inference_mode():
            trace = self._new_trace(ids, capacity, text=text, chat=applied, edits=edits)
            logits, cache = self._forward(trace, ids, None)
            self._remember(trace)
            yield ("start", trace)
            trace.finish_reason = "length"
            while trace.length < capacity:
                if cancel is not None and cancel.is_set():
                    trace.finish_reason = "cancelled"
                    break
                if temperature > 0:
                    token = int(torch.multinomial(torch.softmax(logits / temperature, dim=-1), 1, generator=generator))
                else:
                    token = int(logits.argmax())
                if token in self._stops:
                    trace.finish_reason = "stop"
                    break
                trace.ids.append(token)
                logits, cache = self._forward(trace, [token], cache)
                yield ("token", trace, trace.length - 1)
            yield ("end", trace)

    # ----- reading a trace ---------------------------------------------------

    def summary(self, trace: Trace, start: int = 0, stop: int | None = None) -> dict:
        """JSON-ready values for token positions [start, stop)."""
        stop = trace.length if stop is None else min(stop, trace.length)
        span = slice(start, stop)
        lens_ids = trace.lens_ids[:, span]
        vocabulary = {int(i): self.piece(int(i)) for i in np.unique(lens_ids)}
        return {
            "trace_id": trace.id, "start": start, "stop": stop, "length": trace.length, "n_prompt": trace.n_prompt,
            "tokens": [self.token(i) for i in trace.ids[span]],
            "resid_norm": np.round(trace.resid_norm[:, span], 3).tolist(),
            "attn_norm": np.round(trace.attn_norm[:, span], 3).tolist(),
            "mlp_norm": np.round(trace.mlp_norm[:, span], 3).tolist(),
            "lens_ids": lens_ids.tolist(),
            "lens_probs": np.round(trace.lens_probs[:, span], 4).tolist(),
            "lens_entropy": np.round(trace.lens_entropy[:, span], 3).tolist(),
            "vocabulary": vocabulary,
        }

    def info(self, trace: Trace) -> dict:
        return {"trace_id": trace.id, "text": trace.text, "chat": trace.chat, "length": trace.length,
                "n_prompt": trace.n_prompt, "finish_reason": trace.finish_reason,
                "edits": [{"layer": e.neuron.layer, "unit": e.neuron.unit, "mode": e.mode, "value": e.value} for e in trace.edits]}

    def frame(self, trace: Trace, token: int) -> np.ndarray:
        """All MLP activations at one token: [layers, d_mlp] float16."""
        if not 0 <= token < trace.length:
            raise LiveModelError("Token position is outside the trace")
        return np.ascontiguousarray(trace.mlp[:, token])

    def layer_scale(self, trace: Trace) -> list:
        """A robust magnitude per layer for color scaling: the 99.9th percentile of |activation|."""
        scales = []
        for layer in range(self.n_layers):
            values = np.abs(trace.mlp[layer, : trace.length].astype(np.float32)).ravel()
            if values.size > 400_000:
                values = values[:: values.size // 400_000]
            scales.append(float(max(np.percentile(values, 99.9), 1e-6)))
        return scales

    def neuron_series(self, trace: Trace, neurons) -> dict:
        return {n.key: trace.mlp[n.layer, : trace.length, n.unit].astype(np.float32).round(4).tolist()
                for n in map(self._neuron, neurons)}

    def top_neurons(self, trace: Trace, positions, *, mode: str = "active", k: int = 24,
                    layer: int | None = None, target: int | None = None) -> dict:
        """Rank neurons for the selected token positions.

        - `active`: largest mean activation magnitude at the positions.
        - `selective`: largest standardized difference between the positions and the other tokens.
        - `attribution`: largest direct contribution to the logit of `target`
          at the last selected position. The score is exact for the direct path
          through the final norm at that position; effects through later
          layers are not included.
        """
        import torch
        positions = sorted({int(p) for p in positions})
        if not positions or positions[0] < 0 or positions[-1] >= trace.length:
            raise LiveModelError("Select token positions inside the trace")
        if mode not in ("active", "selective", "attribution"):
            raise LiveModelError("Mode must be active, selective, or attribution")
        k = max(1, min(int(k), 200))
        layers = range(self.n_layers) if layer is None else [int(layer)]
        if layer is not None and not 0 <= int(layer) < self.n_layers:
            raise LiveModelError("Layer is outside the model")
        rest = np.setdiff1d(np.arange(trace.length), positions)
        if mode == "selective" and rest.size < 2:
            raise LiveModelError("Selectivity needs at least two unselected tokens")
        direction = scale = None
        if mode == "attribution":
            position = positions[-1]
            if target is None:
                target = int(trace.lens_ids[self.n_layers, position, 0])
            if not 0 <= int(target) < self.vocab:
                raise LiveModelError("Target token is outside the vocabulary")
            with self._lock, torch.inference_mode():
                direction, scale = self._logit_direction(trace, position, int(target))
        scores, values = [], []
        for index in layers:
            acts = trace.mlp[index, : trace.length].astype(np.float32)
            selected = acts[positions].mean(axis=0)
            if mode == "active":
                score = np.abs(selected)
            elif mode == "selective":
                # The floor keeps near-constant neurons from dominating the ranking.
                score = (selected - acts[rest].mean(axis=0)) / (acts[rest].std(axis=0) + 0.25 * float(acts.std()) + 1e-6)
            else:
                with self._lock, torch.inference_mode():
                    weights = self.adapter.out_weights(self.adapter.blocks[index])
                    per_unit = (direction.to(weights.dtype) @ weights).float().cpu().numpy()
                selected = acts[positions[-1]]
                score = selected * per_unit * scale
            scores.append(score); values.append(selected)
        scores, values = np.stack(scores), np.stack(values)
        ranking = np.abs(scores) if mode == "attribution" else scores
        flat = np.argsort(ranking.ravel())[::-1][:k]
        rows = []
        for item in flat:
            row, unit = divmod(int(item), self.d_mlp)
            rows.append({"layer": int(layers[row]), "unit": unit, "score": float(scores[row, unit]),
                         "value": float(values[row, unit])})
        result = {"mode": mode, "positions": positions, "neurons": rows}
        if mode == "attribution":
            result["target"] = self.token(int(target))
        return result

    def _logit_direction(self, trace: Trace, position: int, target: int):
        """Residual direction and scale whose product with a residual write gives its direct logit effect.

        The final norm is linearized at the recorded residual state: its
        normalization scale at `position` is held fixed.
        """
        norm = self.adapter.final_norm
        direction = self.adapter.unembed.weight[target].float()
        gain = getattr(norm, "weight", None)
        if gain is not None:
            direction = direction * gain.float()
        resid = float(trace.resid_norm[self.n_layers, position])
        if self._centered_norm:
            direction = direction - direction.mean()
            # LayerNorm divides by the standard deviation of the centered state.
            # Recompute it from the stored state to keep the scale exact.
            scale = self._final_state_scale(trace, position, centered=True)
        else:
            scale = math.sqrt(self.d_model) / max(resid, 1e-9)
        return direction, scale

    def _final_state_scale(self, trace: Trace, position: int, *, centered: bool) -> float:
        import torch
        sink = {"mlp": {}, "attn": {}, "mlp_write": {}, "resid": {}}
        tensor = torch.tensor([trace.ids[: position + 1]], device=self.device)
        with self._hooks(trace.edits, sink):
            self.adapter.backbone(input_ids=tensor, use_cache=False, return_dict=True)
        state = sink["resid"][self.n_layers][-1].float()
        if centered:
            state = state - state.mean()
        eps = float(getattr(self.adapter.final_norm, "eps", 1e-5))
        return 1.0 / math.sqrt(float(state.pow(2).mean()) + eps)

    def attention(self, trace: Trace, layer: int) -> np.ndarray:
        """Attention weights of one layer over the whole trace: [heads, tokens, tokens] uint8, 255 = 1.0."""
        import torch
        if not 0 <= layer < self.n_layers:
            raise LiveModelError("Layer is outside the model")
        captured = {}

        def hook(module, args, output):
            weights = output[1] if isinstance(output, (tuple, list)) and len(output) > 1 else None
            captured["weights"] = weights
            raise _StopForward

        tensor = torch.tensor([trace.ids[: trace.length]], device=self.device)
        with self._lock, torch.inference_mode(), self._hooks(trace.edits, None):
            handle = self.adapter.attention(self.adapter.blocks[layer]).register_forward_hook(hook)
            try:
                self.adapter.backbone(input_ids=tensor, use_cache=False, return_dict=True, output_attentions=True)
            except _StopForward:
                pass
            finally:
                handle.remove()
        weights = captured.get("weights")
        if weights is None:
            raise LiveModelError("This model does not expose attention weights. Load it with eager attention.")
        return (weights[0].float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()

    def neuron_profile(self, neuron: Neuron, *, k: int = 16) -> dict:
        """Tokens whose logits the neuron's output weights raise or lower most.

        This is the direct path only: the output weight vector passed through
        the final norm gain and the unembedding, with the norm scale left out.
        """
        import torch
        neuron = self._neuron(neuron)
        k = max(1, min(int(k), 64, self.vocab // 2))
        with self._lock, torch.inference_mode():
            weights = self.adapter.out_weights(self.adapter.blocks[neuron.layer])
            vector = weights[:, neuron.unit].float()
            norm = float(vector.norm())
            gain = getattr(self.adapter.final_norm, "weight", None)
            if self._centered_norm:
                vector = vector - vector.mean()
            if gain is not None:
                vector = vector * gain.float()
            effect = (self.adapter.unembed.weight.float() @ vector).cpu()
        effect = effect - effect.mean()
        top, bottom = effect.topk(k), (-effect).topk(k)
        rows = lambda found, sign: [{**self.token(int(i)), "effect": float(sign * v)} for v, i in zip(found.values, found.indices)]
        return {"layer": neuron.layer, "unit": neuron.unit, "output_norm": norm,
                "promotes": rows(top, 1.0), "suppresses": rows(bottom, -1.0),
                "effect_std": float(effect.std())}


def pick_device(requested: str = "auto") -> str:
    import torch
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_live_model(path, *, model_id: str | None = None, device: str = "auto", dtype: str = "auto",
                    trace_budget_bytes: int = 1 << 30) -> LiveModel:
    """Load a local checkpoint with eager attention. This call does not use the network."""
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    transformers.utils.logging.disable_progress_bar()
    device = pick_device(device)
    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    if dtype == "auto":
        config = transformers.AutoConfig.from_pretrained(str(path), local_files_only=True)
        raw = config.to_dict()
        stored = str(raw.get("dtype") or raw.get("torch_dtype") or "float32").replace("torch.", "")
        dtype = "float32" if device == "cpu" or stored == "float32" else "bfloat16"
    if dtype not in ("float32", "bfloat16", "float16"):
        raise LiveModelError("dtype must be auto, float32, bfloat16, or float16")
    kwargs = dict(local_files_only=True, attn_implementation="eager", low_cpu_mem_usage=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(str(path), dtype=getattr(torch, dtype), **kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=getattr(torch, dtype), **kwargs)
    model.to(device)
    return LiveModel(model, tokenizer, model_id=model_id or str(path), trace_budget_bytes=trace_budget_bytes)


__all__ = ["LiveModel", "LiveModelError", "Trace", "Neuron", "NeuronEdit", "load_live_model", "pick_device", "LENS_TOP_K"]
