# Native text sites

`NativeTorchEngine` adds two narrow FP32 eager adapters for CPU or CUDA. Existing `TorchEngine` residual behavior is unchanged.

| Architecture | Quantity | Tensor before selection | Meaning |
|---|---|---|---|
| Pinned GPT-2 | `attention_head_output` | batch, token, head, head_dim | Attention probability × value vectors, immediately before `attn.c_proj`; not probabilities, not projected residual contributions |
| Pinned dense Qwen3-0.6B | `gate_preactivation` | batch, token, neuron | `gate_proj(x)`, preserving negative values |
| Qwen3 | `gate_activation` | batch, token, neuron | `silu(gate_proj(x))`, not ReLU |
| Qwen3 | `up_projection` | batch, token, neuron | `up_proj(x)`, preserving signs |
| Qwen3 | `mlp_product` | batch, token, neuron | `silu(gate_proj(x)) * up_proj(x)`, before `down_proj` |

Qwen's MLP input is the decoder's post-attention RMS-normalized residual. GPT-2 head vectors come from attention on the pre-attention layer-normalized residual. Qwen attention-head/GQA hooks are unsupported: its 16 query / 8 KV heads are not exposed or conflated with GPT-2's ordinary heads. Model identity, adapter version, module coordinate, quantity, axes and explicit selection travel with each feature. Sites from a different checkpoint or adapter fail before model execution.

Use `engine.site(name, quantity, layer, neurons=(...), heads=(...), tokens=..., model_identity=...)` with exactly one nonempty explicit unit selector. Supported prompt token selectors are last, slice and full_sequence. All examples are processed in bounded existing checkpoint units; only selected layers/tokens/units are retained. No all-layer/all-neuron enumeration occurs implicitly.

`NativeInterventionSite.from_capture(site)` creates the corresponding write coordinate. `NativeCoordinatePatch` supports scalar scale (one is identity, zero ablation) and replacement by a scalar or exact selected tensor shape. It edits only declared coordinates. Gate edits recompute activation/product; product edits leave the recorded gate/up unchanged. During greedy generation the selected positions remain anchored to the original prompt. Decode-token edits, other operators, architectures and device/dtype combinations fail explicitly. Scoped hooks and temporary MLP forwards clean up even on exceptions; explicit NativeSession forwards preserve gradients when requested.

`ExpertLocalCoordinates` describes observed routed tokens and positive mixture weights for one expert. Unrouted tokens have no record, not measured zeros. A tiny explicit mixture fixture verifies this schema; no real MoE engine capability is advertised.

## Prepare and run one real example

Use the exact isolated `core-local` environment installation from [local pack setup](../examples/local_research/phase_00/README.md). The pinned core lock already includes the required Transformers implementation; no shared environment modification is required. Prepare the official checkpoint separately:

```bash
export XENON_NATIVE_MODEL_CACHE="$HOME/.cache/xenon/qwen3-0.6b-c1899de"
examples/local_research/.cache/runtime/bin/hf download Qwen/Qwen3-0.6B \
  config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json README.md LICENSE \
  --revision c1899de289a04d12100db370d81485cdf75e47ca --local-dir "$XENON_NATIVE_MODEL_CACHE"
export XENON_NATIVE_ARCHITECTURE=qwen3
export XENON_HOME="$HOME/.xenon-native-smoke"
export PYTHONPATH="$PWD"
examples/local_research/.cache/runtime/bin/python -m pipelines_v2.cli workflow run \
  --file platform/examples/07_native_sites.py --profile local-scratch \
  --scratch-model-cache "$XENON_NATIVE_MODEL_CACHE" --run-id wr_native_001
```

This command captures three selected neurons for each of the four Qwen quantities, performs one selected gate ablation with two generated tokens, and produces a local ReportSpec artifact. It uses one plain text prompt, no chat template, no thinking-mode prompt wrapper and no network during execution. The default scratch envelope enforces 8GiB aggregate RSS, 600s and 256MiB outputs. Use a new run ID for a rerun.

For GPT-2, use the prepared pinned GPT-2 cache and `XENON_NATIVE_ARCHITECTURE=gpt2`; the same workflow selects head zero before projection. Synthetic tensor oracles verify both adapters, and a real Qwen CPU recipe has passed. Modal L4 FP32/eager capture and edits also passed. MPS, Qwen3-32B and real MoE remain outside the `NativeTorchEngine` contract. The separate interactive Qwen3 microscope below supports a loaded 32B model. These checks establish plumbing, not research findings.

## Configurable CPU/Modal execution

`NativeTorchEngine(..., device='cuda')` supports the same pinned GPT-2 head and Qwen3 MLP coordinates on Modal FP32/eager execution. Typed selections, datasets and intervention values remain caller-owned. Native route pairs/sites/IG intervals are bounded by explicit `max_work_units` and token budgets rather than the earlier fixture caps. See [LLM_RESEARCH.md](LLM_RESEARCH.md); larger architectures, GQA head mappings and MoE adapters are separate work.

## Interactive dense Qwen3 microscope

`pipelines_v2.engine.native.microscope.QwenNeuronMicroscope` supports direct,
interactive neuron capture and cached generation for a loaded dense Qwen3 model.
It captures gate input, SiLU(gate), up projection, and the product before
`down_proj`. `Neuron(layer, unit)` uses zero-based coordinates. `NeuronEdit`
supports `replace`, `scale`, and `add` on the product at every prompt and decode
token. Model arithmetic remains in the loaded dtype; captures use float32.

This API is separate from the serialized `NativeSite` workflow contract above.
It does not extend that contract's supported revisions or prompt-only edits.
The caller owns checkpoint preparation, runtime identity, storage, and model
placement. Use the model's exact pinned revision. `capture_ids` accepts one
sequence of at most 8,192 tokens and 1–128 selected neurons. `generate` accepts
up to 512 output tokens within the same 8,192-token session limit.

```python
from pipelines_v2.engine.native.microscope import (
    Neuron, NeuronEdit, QwenNeuronMicroscope,
)

scope = QwenNeuronMicroscope(model, tokenizer)
site = Neuron(layer=4, unit=8476)
observations = scope.inspect("Hayao Miyazaki directed Spirited Away.", [site])
comparison = scope.compare(
    "Recommend an animated film.",
    NeuronEdit(site, mode="replace", value=20),
    max_tokens=128,
)
```

`compare` returns greedy baseline and edited completions, the edit scope, and the
maximum first-token logit difference. A strong edit can damage generation.
Use observed activation ranges to select strengths. This result is an
intervention observation, not a claim that a neuron has one meaning.

The microscope retains up to eight baseline outputs per loaded model instance.
The cache key includes the exact text, output token budget, and chat mode.
Changing the edit reuses a matching baseline. Only CPU outputs are cached.
Call `clear_baseline_cache()` after an external change to model weights or
tokenizer settings. `compare` reports cache use, baseline and steered execution
time, model-lock wait, and steered tokens per second. These worker timings exclude
remote dispatch and model loading.

## Live session and model atlas

Two modules support the Scope page of the interface. They are also usable from Python.
Neither extends the serialized `NativeSite` workflow contract.

`pipelines_v2.engine.native.atlas` describes a checkpoint directory without
loading it. `describe_model(path)` reads `config.json` and safetensors headers
and returns dimensions, parameter counts by group, and the per-layer tensor
list. For GPT-2, dense Llama-style, and Qwen3 MoE configs it derives the shapes
from the config when the weights are absent. `weight_preview(path, tensor)`
reads one tensor through a memory map and returns a grid of block
root-mean-square values, exact row and column norms, and summary statistics.
The atlas does not import torch.

`pipelines_v2.engine.native.live.LiveModel` holds one loaded causal language
model and records a `Trace` for a token sequence:

| Quantity | Shape | Meaning |
|---|---|---|
| `mlp` | layers × tokens × d_mlp, float16 | Input of the MLP output projection: post-GELU for GPT-2, the SwiGLU product for Llama-style blocks |
| `resid_norm` | (layers + 1) × tokens | Residual stream norm before block 0 and after each block |
| `attn_norm`, `mlp_norm` | layers × tokens | Norm of each attention and MLP write |
| `lens_ids`, `lens_probs`, `lens_entropy` | (layers + 1) × tokens | Final norm and unembedding applied to each residual state; top 5 tokens |

```python
from pipelines_v2.engine.native.live import Neuron, NeuronEdit, load_live_model

live = load_live_model("/path/to/checkpoint", device="auto")
trace = live.trace("The Eiffel Tower is located in the city of")
found = live.top_neurons(trace, [trace.length - 1], mode="attribution", k=10)
site = Neuron(found["neurons"][0]["layer"], found["neurons"][0]["unit"])
for event in live.generate("The Eiffel Tower is located in the city of",
                           max_new_tokens=32, edits=[NeuronEdit(site, "scale", 0.0)]):
    ...
```

- `load_live_model` uses local files only and eager attention. `device="auto"`
  selects CUDA, then MPS, then CPU. The default dtype is the checkpoint dtype
  on an accelerator and float32 on CPU.
- `generate` extends the trace one token at a time with a key-value cache.
  Each generated token passes through the model before its event, so the trace
  holds its activations. Decoding is greedy at temperature 0.
- A `NeuronEdit` applies at every prompt and decode token. The trace stores the
  edited values, which are the values that the model used.
- `top_neurons` ranks by activation magnitude (`active`), by a standardized
  difference against the other tokens of the same text (`selective`), or by
  direct contribution to one token's logit (`attribution`). Attribution holds
  the final norm scale fixed at the recorded state. It does not include paths
  through later layers.
- `neuron_profile` passes a neuron's output weights through the final norm gain
  and the unembedding. It is a property of the weights and does not depend on a prompt.
- `attention(trace, layer)` runs the sequence again and returns one layer's weights.

Limits: one sequence per trace; `max_tokens` follows a 1 GiB activation budget
(about 1,200 tokens for Qwen3-8B); raw prompts use the tokenizer's default
special tokens, and chat prompts use the chat template with thinking disabled.
bfloat16 values near 4,096 have a resolution of 32, so a cached generation and
an uncached forward pass can differ by one step at the largest activations.
These observations are single-prompt evidence. Check a neuron on many texts
before you describe what it responds to.

