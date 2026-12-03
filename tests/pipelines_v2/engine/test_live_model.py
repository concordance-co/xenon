import numpy as np
import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from pipelines_v2.engine.native.live import LiveModel, LiveModelError, Neuron, NeuronEdit

pytestmark = pytest.mark.interp


class Tokenizer:
    """Maps each character to a token id; enough for deterministic tests."""
    all_special_ids = [31]
    eos_token_id = 31
    chat_template = None

    def encode(self, text, **kwargs):
        return [1 + (ord(c) % 29) for c in text]

    def decode(self, ids, **kwargs):
        return "".join(chr(97 + (i % 26)) for i in ids)


def _model(family):
    torch.manual_seed(7)
    if family == "gpt2":
        config = transformers.GPT2Config(vocab_size=32, n_positions=64, n_embd=16, n_layer=3, n_head=2,
                                         eos_token_id=31, bos_token_id=31, attn_pdrop=0, embd_pdrop=0, resid_pdrop=0)
        return transformers.GPT2LMHeadModel(config).eval()
    config = transformers.Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=24, num_hidden_layers=3,
                                      num_attention_heads=2, num_key_value_heads=1, head_dim=8,
                                      max_position_embeddings=64, eos_token_id=31)
    model = transformers.Qwen3ForCausalLM(config).eval()
    model.config._attn_implementation = "eager"
    return model


@pytest.fixture(params=["gpt2", "swiglu"])
def live(request):
    model = _model(request.param)
    if request.param == "gpt2":
        model.config._attn_implementation = "eager"
    return LiveModel(model, Tokenizer(), model_id=request.param)


def _own_hooks(live):
    return sum(len(m._forward_pre_hooks) for m in live.model.modules())


def test_trace_matches_reference_capture_and_logits(live):
    ids = live.encode("hello world")[0]
    seen = {}
    handles = [live.adapter.mlp_out(block).register_forward_pre_hook(
        lambda module, args, layer=layer: seen.__setitem__(layer, args[0][0].detach().clone()))
        for layer, block in enumerate(live.adapter.blocks)]
    with torch.inference_mode():
        logits = live.model(input_ids=torch.tensor([ids])).logits[0]
    for handle in handles:
        handle.remove()
    trace = live.trace("hello world")
    assert trace.length == len(ids) and trace.mlp.shape == (live.n_layers, len(ids), live.d_mlp)
    for layer in range(live.n_layers):
        assert np.allclose(trace.mlp[layer], seen[layer].numpy(), atol=2e-3, rtol=2e-3)
    # The lens at the last residual state is the model's own next-token distribution.
    probs = torch.softmax(logits, dim=-1)
    assert np.array_equal(trace.lens_ids[live.n_layers, :, 0], probs.argmax(-1).numpy())
    assert np.allclose(trace.lens_probs[live.n_layers, :, 0], probs.max(-1).values.numpy(), atol=1e-5)
    entropy = -(probs * probs.log()).sum(-1).numpy()
    assert np.allclose(trace.lens_entropy[live.n_layers], entropy, atol=1e-4)
    assert _own_hooks(live) == 0


def test_generation_extends_trace_and_matches_uncached_forward(live):
    events = list(live.generate("abc", max_new_tokens=6))
    assert events[0][0] == "start" and events[-1][0] == "end"
    trace = events[-1][1]
    steps = [e for e in events if e[0] == "token"]
    assert trace.length == trace.n_prompt + len(steps)
    assert [e[2] for e in steps] == list(range(trace.n_prompt, trace.length))
    with torch.inference_mode():
        reference = live._new_trace(trace.ids, trace.length, text="", chat=False, edits=())
        live._forward(reference, trace.ids, None)
        greedy = live.model(input_ids=torch.tensor([trace.ids])).logits[0].argmax(-1).tolist()
    assert np.allclose(reference.mlp, trace.mlp[:, : trace.length], atol=2e-3, rtol=2e-3)
    assert np.allclose(reference.resid_norm, trace.resid_norm[:, : trace.length], rtol=1e-3, atol=1e-3)
    # Greedy decoding: each generated token is the model's top prediction at the previous position.
    for position in range(trace.n_prompt, trace.length):
        assert trace.ids[position] == greedy[position - 1]
    assert _own_hooks(live) == 0


def test_edits_apply_to_prompt_and_decode_tokens_and_are_removed(live):
    neuron = Neuron(1, 4)
    baseline = live.trace("steer me")
    unchanged = live.trace("steer me", edits=[NeuronEdit(neuron, "scale", 1.0)])
    assert np.array_equal(baseline.mlp, unchanged.mlp)
    events = list(live.generate("steer me", max_new_tokens=4, edits=[NeuronEdit(neuron, "replace", 9.0)]))
    steered = events[-1][1]
    assert np.allclose(steered.mlp[1, : steered.length, 4], 9.0)
    assert not np.allclose(steered.mlp[2, : baseline.length], baseline.mlp[2])
    assert np.array_equal(steered.mlp[0, : baseline.length], baseline.mlp[0])
    again = live.trace("steer me")
    assert np.array_equal(again.mlp, baseline.mlp)
    with pytest.raises(LiveModelError):
        live.trace("x", edits=[NeuronEdit(Neuron(99, 0), "add", 1.0)])
    assert _own_hooks(live) == 0


def test_attribution_scores_are_direct_logit_contributions(live):
    trace = live.trace("attribute this")
    position = trace.length - 1
    target = int(trace.lens_ids[live.n_layers, position, 0])
    result = live.top_neurons(trace, [position], mode="attribution", target=target, k=live.d_mlp, layer=1)
    assert result["target"]["id"] == target and len(result["neurons"]) == live.d_mlp
    row = result["neurons"][0]
    captured = {}
    handle = live.adapter.blocks[-1].register_forward_hook(
        lambda module, args, output: captured.__setitem__(
            "state", (output[0] if isinstance(output, tuple) else output)[0, -1].clone()))
    with torch.inference_mode():
        live.adapter.backbone(input_ids=torch.tensor([trace.ids]))
        handle.remove()
        state = captured["state"]
        direction, scale = live._logit_direction(trace, position, target)
        # The score is the neuron's residual write read out along the target direction.
        write = live.adapter.out_weights(live.adapter.blocks[1])[:, row["unit"]] * float(trace.mlp[1, position, row["unit"]])
        assert float(direction @ write) * scale == pytest.approx(row["score"], rel=2e-2, abs=1e-4)
        # The same readout applied to the whole final state reproduces the true logit,
        # so per-neuron scores are in logit units.
        norm = live.adapter.final_norm
        true_logit = float(live.adapter.unembed(norm(state))[target])
        bias = getattr(norm, "bias", None)
        offset = float(live.adapter.unembed.weight[target] @ bias) if bias is not None else 0.0
    assert float(direction @ state) * scale + offset == pytest.approx(true_logit, rel=1e-3, abs=1e-3)
    assert _own_hooks(live) == 0


def test_rankings_series_frames_and_profile(live):
    trace = live.trace("rank the neurons here")
    active = live.top_neurons(trace, [2], mode="active", k=5)
    best = active["neurons"][0]
    assert abs(best["value"]) == pytest.approx(float(np.abs(trace.mlp[:, 2].astype(np.float32)).max()), rel=1e-3)
    selective = live.top_neurons(trace, [2, 3], mode="selective", k=5)
    assert len(selective["neurons"]) == 5
    series = live.neuron_series(trace, [Neuron(best["layer"], best["unit"])])
    assert series[f"{best['layer']}:{best['unit']}"][2] == pytest.approx(best["value"] if best["value"] else 0.0, abs=1e-3)
    frame = live.frame(trace, 2)
    assert frame.shape == (live.n_layers, live.d_mlp) and frame.dtype == np.float16
    assert len(live.layer_scale(trace)) == live.n_layers
    profile = live.neuron_profile(Neuron(0, 0), k=4)
    assert len(profile["promotes"]) == 4 and profile["promotes"][0]["effect"] >= profile["promotes"][-1]["effect"] > 0
    assert profile["suppresses"][0]["effect"] < 0
    with pytest.raises(LiveModelError):
        live.top_neurons(trace, [999])
    with pytest.raises(LiveModelError):
        live.frame(trace, trace.length)


def test_attention_rows_sum_to_one_and_are_causal(live):
    trace = live.trace("attend to me")
    weights = live.attention(trace, 1)
    assert weights.shape == (2, trace.length, trace.length) and weights.dtype == np.uint8
    assert np.all(np.abs(weights.astype(np.int32).sum(-1) - 255) <= trace.length)
    assert np.all(np.triu(weights, k=1) == 0)
    assert _own_hooks(live) == 0


def test_limits_and_trace_eviction(live):
    live.max_traces = 2
    first = live.trace("one")
    live.trace("two"); live.trace("three")
    with pytest.raises(KeyError):
        live.get_trace(first.id)
    live.trace_budget_bytes = live.n_layers * live.d_mlp * 2 * 4
    assert live.max_tokens == 4
    with pytest.raises(LiveModelError):
        live.trace("too long for the budget")
    with pytest.raises(LiveModelError):
        list(live.generate("abcd", max_new_tokens=4))
    assert next(live.generate("ab", max_new_tokens=8))[1].capacity == 4
