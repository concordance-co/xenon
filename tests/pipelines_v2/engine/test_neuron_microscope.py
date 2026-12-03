import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM
from pipelines_v2.engine.native.microscope import Neuron, NeuronEdit, QwenNeuronMicroscope


def microscope():
    torch.manual_seed(3)
    config=Qwen3Config(vocab_size=32,hidden_size=16,intermediate_size=24,
                      num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=1,
                      head_dim=8,max_position_embeddings=128,eos_token_id=31)
    model=Qwen3ForCausalLM(config).eval()
    class Tokenizer:
        def encode(self,text,**kwargs):return [1,2,3]
        def decode(self,ids,**kwargs):return ','.join(map(str,ids))
    return QwenNeuronMicroscope(model,Tokenizer())


def test_capture_matches_native_product_and_restores_hooks():
    m=microscope();n=Neuron(1,4);seen=[]
    handle=m.model.model.layers[1].mlp.down_proj.register_forward_pre_hook(
        lambda module,args:seen.append(args[0][0,:,4].detach().clone()))
    values=m.capture_ids([1,2,3],[n])[n.key]
    handle.remove()
    assert torch.equal(torch.tensor(values['product']),seen[0])
    assert torch.allclose(torch.tensor(values['product']),torch.tensor(values['activated_gate'])*torch.tensor(values['up']))
    assert not m.model.model.layers[1].mlp.down_proj._forward_pre_hooks


def test_cached_generation_noop_edit_and_strong_edit():
    m=microscope();n=Neuron(0,4)
    original=m.generate('test',max_tokens=5,chat=False)
    same=m.compare('test',NeuronEdit(n,'scale',1),max_tokens=5,chat=False)
    assert same['first_logit_max_delta']==0
    assert same['baseline']['token_ids']==same['steered']['token_ids']
    changed=m.compare('test',NeuronEdit(n,'replace',100),max_tokens=5,chat=False)
    assert changed['first_logit_max_delta']>0.01
    after=m.generate('test',max_tokens=5,chat=False)
    assert torch.equal(original['first_logits'],after['first_logits'])
    assert original['token_ids']==after['token_ids']


def test_edit_applies_on_decode_and_cleanup_on_failure():
    m=microscope();n=Neuron(0,4);seen=[]
    with m.hooks(edit=NeuronEdit(n,'replace',9)):
        h=m.model.model.layers[0].mlp.down_proj.register_forward_pre_hook(
            lambda module,args:seen.append(args[0][...,4].detach().clone()))
        m.generate('test',max_tokens=3,chat=False)
        h.remove()
    assert len(seen)>=2
    assert seen[0].shape[-1]==3 and seen[1].shape[-1]==1
    assert all(torch.all(v==9) for v in seen)
    with pytest.raises(RuntimeError):
        with m.hooks(edit=NeuronEdit(n,'add',2)):
            raise RuntimeError('failure')
    assert not m.model.model.layers[0].mlp.down_proj._forward_pre_hooks
    with pytest.raises(ValueError):m.capture_ids([1],[Neuron(2,0)])


def test_concurrent_capture_and_edit_do_not_leak():
    from concurrent.futures import ThreadPoolExecutor
    m=microscope();n=Neuron(0,4)
    expected=m.capture_ids([1,2,3],[n])
    with ThreadPoolExecutor(max_workers=2) as pool:
        generation=pool.submit(m.compare,'test',NeuronEdit(n,'replace',100),max_tokens=3,chat=False)
        capture=pool.submit(m.capture_ids,[1,2,3],[n])
        assert generation.result()['first_logit_max_delta']>0
        assert capture.result()==expected
    assert m.capture_ids([1,2,3],[n])==expected


def test_baseline_cache_is_exact_bounded_and_independent_of_edit():
    m=microscope();n=Neuron(0,4)
    first=m.compare('one',NeuronEdit(n,'scale',1),max_tokens=3,chat=False)
    repeat=m.compare('one',NeuronEdit(n,'replace',50),max_tokens=3,chat=False)
    assert first['timings']['baseline_cached'] is False
    assert repeat['timings']['baseline_cached'] is True
    assert first['baseline']==repeat['baseline']
    repeat['baseline']['token_ids'].clear()
    again=m.compare('one',NeuronEdit(n,'scale',1),max_tokens=3,chat=False)
    assert again['baseline']==first['baseline']
    changed_length=m.compare('one',NeuronEdit(n,'scale',1),max_tokens=2,chat=False)
    assert changed_length['timings']['baseline_cached'] is False
    for i in range(8):m.compare(str(i),NeuronEdit(n,'scale',1),max_tokens=1,chat=False)
    assert len(m._baselines)==8
    assert ('one',3,False) not in m._baselines
    m.clear_baseline_cache()
    assert not m._baselines
