"""Interactive dense Qwen3 neuron capture and cached generation.

This adapter is independent of the serialized NativeSite workflow contract.
Coordinates are zero-based MLP intermediate units. Edits act on the SwiGLU
product, immediately before down_proj, on every prompt and decode token.
"""
from contextlib import contextmanager
from collections import OrderedDict
from copy import deepcopy
from time import perf_counter
from dataclasses import dataclass
import math
import threading


@dataclass(frozen=True)
class Neuron:
    layer: int
    unit: int

    @property
    def key(self):
        return f"{self.layer}:{self.unit}"


@dataclass(frozen=True)
class NeuronEdit:
    neuron: Neuron
    mode: str
    value: float

    def __post_init__(self):
        if self.mode not in ('replace', 'scale', 'add') or not math.isfinite(self.value):
            raise ValueError('Use a finite replace, scale, or add edit')


class QwenNeuronMicroscope:
    """One model per instance; scoped hooks; serialized calls; no training."""

    def __init__(self, model, tokenizer):
        if model.config.model_type != 'qwen3' or model.config.hidden_act != 'silu':
            raise ValueError('Microscope requires dense Qwen3 with SiLU')
        self.model = model.eval()
        self.tokenizer = tokenizer
        self._lock = threading.RLock()
        self._baselines = OrderedDict()

    def validate(self, neurons):
        neurons = tuple(neurons)
        if not neurons or len(neurons) > 128 or len(set(neurons)) != len(neurons):
            raise ValueError('Select 1–128 distinct neurons')
        for n in neurons:
            if type(n.layer) is not int or type(n.unit) is not int or not (
                0 <= n.layer < self.model.config.num_hidden_layers and
                0 <= n.unit < self.model.config.intermediate_size
            ):
                raise ValueError(f'Invalid neuron: {n}')
        return neurons

    @contextmanager
    def hooks(self, neurons=(), edit=None):
        import torch
        if neurons:
            self.validate(neurons)
        if edit:
            self.validate([edit.neuron])
        handles = []
        values = {n.key: {} for n in neurons}
        layers = {n.layer for n in neurons}
        if edit:
            layers.add(edit.neuron.layer)
        try:
            for layer in layers:
                selected = tuple(n for n in neurons if n.layer == layer)
                mlp = self.model.model.layers[layer].mlp
                def gate_hook(module, args, output, selected=selected):
                    for n in selected:
                        values[n.key]['gate'] = output[0, :, n.unit].detach().float().cpu()
                        # Apply activation in the model dtype, before float32 storage.
                        values[n.key]['activated_gate'] = torch.nn.functional.silu(output[0, :, n.unit]).detach().float().cpu()
                def up_hook(module, args, output, selected=selected):
                    for n in selected:
                        values[n.key]['up'] = output[0, :, n.unit].detach().float().cpu()
                def product_hook(module, args, selected=selected, layer=layer):
                    product = args[0]
                    for n in selected:
                        values[n.key]['product'] = product[0, :, n.unit].detach().float().cpu()
                    if edit and edit.neuron.layer == layer:
                        product = product.clone()
                        unit = edit.neuron.unit
                        if edit.mode == 'replace':
                            product[..., unit] = edit.value
                        elif edit.mode == 'scale':
                            product[..., unit] *= edit.value
                        else:
                            product[..., unit] += edit.value
                        if not torch.isfinite(product[..., unit]).all():
                            raise ValueError('Edit overflowed the model dtype')
                        return (product, *args[1:])
                if selected:
                    handles.append(mlp.gate_proj.register_forward_hook(gate_hook))
                    handles.append(mlp.up_proj.register_forward_hook(up_hook))
                handles.append(mlp.down_proj.register_forward_pre_hook(product_hook))
            yield values
        finally:
            for handle in handles:
                handle.remove()

    def capture_ids(self, ids, neurons):
        import torch
        neurons = self.validate(neurons)
        if not ids or len(ids) > min(8192, self.model.config.max_position_embeddings):
            raise ValueError('Capture needs 1–8192 tokens within the model context')
        if any(type(i) is not int or not 0 <= i < self.model.config.vocab_size for i in ids):
            raise ValueError('Token ID outside the model vocabulary')
        tensor = torch.tensor([ids], device=self.model.device)
        with self._lock, torch.inference_mode(), self.hooks(neurons) as values:
            # No vocabulary projection: corpus scanning needs only the backbone.
            self.model.model(input_ids=tensor, use_cache=False, return_dict=True)
        return {key: {q: v.tolist() for q, v in row.items()} for key, row in values.items()}

    def inspect(self, text, neurons):
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        values = self.capture_ids(ids, neurons)
        return {'ids': ids, 'tokens': [self.tokenizer.decode([i]) for i in ids], 'values': values}

    def generate(self, text, *, max_tokens=128, edit=None, chat=True):
        import torch
        if type(max_tokens) is not int or not 1 <= max_tokens <= 512:
            raise ValueError('Generate 1–512 tokens')
        if chat:
            text = self.tokenizer.apply_chat_template(
                [{'role': 'user', 'content': text}], tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if not ids or len(ids) + max_tokens > min(8192, self.model.config.max_position_embeddings):
            raise ValueError('Prompt and completion exceed the 8192 token session limit')
        tensor = torch.tensor([ids], device=self.model.device)
        generated = []
        cache = None
        first_logits = None
        eos = self.model.generation_config.eos_token_id
        stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
        with self._lock, torch.inference_mode(), self.hooks(edit=edit):
            for _ in range(max_tokens):
                out = self.model(input_ids=tensor, past_key_values=cache, use_cache=True,
                                 return_dict=True, logits_to_keep=1)
                logits = out.logits[0, -1].float()
                if not torch.isfinite(logits).all():
                    raise ValueError('Nonfinite generation logits')
                if first_logits is None:
                    first_logits = logits.cpu()
                token = int(logits.argmax())
                generated.append(token)
                if token in stops:
                    break
                cache = out.past_key_values
                tensor = torch.tensor([[token]], device=self.model.device)
        return {'text': self.tokenizer.decode(generated, skip_special_tokens=True),
                'token_ids': generated, 'prompt_tokens': len(ids),
                'finish_reason': 'stop' if generated[-1] in stops else 'length',
                'first_logits': first_logits}

    def clear_baseline_cache(self):
        """Call after any external change to model weights or tokenizer settings."""
        with self._lock:
            self._baselines.clear()

    def compare(self, text, edit, *, max_tokens=128, chat=True):
        # Keep the two passes together even when callers share the instance.
        requested = perf_counter()
        key = (text, max_tokens, chat)
        with self._lock:
            started = perf_counter()
            cached = key in self._baselines
            if cached:
                self._baselines.move_to_end(key)
                baseline = deepcopy(self._baselines[key])
            else:
                baseline = self.generate(text, max_tokens=max_tokens, chat=chat)
                # Cache only detached CPU outputs, never KV caches or CUDA tensors.
                self._baselines[key] = deepcopy(baseline)
                if len(self._baselines) > 8:
                    self._baselines.popitem(last=False)
            baseline_done = perf_counter()
            steered = self.generate(text, max_tokens=max_tokens, edit=edit, chat=chat)
            finished = perf_counter()
        left = baseline.pop('first_logits')
        right = steered.pop('first_logits')
        return {'baseline': baseline, 'steered': steered,
                'first_logit_max_delta': float((left - right).abs().max()),
                'edit': {'neuron': edit.neuron.key, 'mode': edit.mode, 'value': edit.value,
                         'quantity': 'mlp_product', 'scope': 'all prompt and decode tokens'},
                'decoding': 'greedy', 'chat': chat, 'thinking': False if chat else None,
                'timings': {'baseline_cached': cached,
                            'model_queue_seconds': started - requested,
                            'baseline_seconds': baseline_done - started,
                            'steered_seconds': finished - baseline_done,
                            'worker_seconds': finished - requested,
                            'steered_tokens_per_second': len(steered['token_ids']) / max(finished - baseline_done, 1e-9)}}
