from dataclasses import replace

import pytest
import torch

from nemotron.config import NemotronConfig
from nemotron.generation import generate_ids
from nemotron.mamba2 import GatedRMSNorm, Mamba2
from nemotron.model import Attention, NemotronForCausalLM


def test_grouped_norm_gates_before_normalizing():
    norm = GatedRMSNorm(4, 2, eps=0.1)
    values = torch.tensor([[[1., 2., 3., 4.]]])
    gate = torch.tensor([[[0., 1., -1., 2.]]])
    gated = values * torch.nn.functional.silu(gate)
    expected = torch.cat([
        gated[..., :2] / torch.sqrt(gated[..., :2].square().mean(-1, keepdim=True) + 0.1),
        gated[..., 2:] / torch.sqrt(gated[..., 2:].square().mean(-1, keepdim=True) + 0.1),
    ], dim=-1)
    torch.testing.assert_close(norm(values, gate), expected)


@pytest.mark.parametrize("kernel", [1, 4])
def test_mamba_cached_chunks_match_full_sequence(kernel):
    torch.manual_seed(9)
    config = replace(NemotronConfig.tiny(), conv_kernel=kernel)
    mixer = Mamba2(config).eval()
    values = torch.randn(2, 7, config.hidden_size)
    expected = mixer(values)
    prefix, state = mixer.forward_cached(values[:, :1])
    old_conv, old_ssm = state.conv.clone(), state.ssm.clone()
    middle, second_state = mixer.forward_cached(values[:, 1:4], state)
    tail, third_state = mixer.forward_cached(values[:, 4:6], second_state)
    last, final_state = mixer.step(values[:, 6:], third_state)
    torch.testing.assert_close(torch.cat((prefix, middle, tail, last), dim=1), expected)
    torch.testing.assert_close(state.conv, old_conv)
    torch.testing.assert_close(state.ssm, old_ssm)
    assert final_state.conv.shape == (2, config.conv_dim, kernel)
    assert final_state.ssm.dtype == torch.float32


def test_attention_matches_explicit_grouped_causal_attention():
    torch.manual_seed(10)
    config = NemotronConfig.tiny()
    attention = Attention(config)
    values = torch.randn(2, 5, config.hidden_size)
    query = attention.q_proj(values).reshape(2, 5, 4, 6).transpose(1, 2)
    key = attention.k_proj(values).reshape(2, 5, 2, 6).transpose(1, 2).repeat_interleave(2, 1)
    value = attention.v_proj(values).reshape(2, 5, 2, 6).transpose(1, 2).repeat_interleave(2, 1)
    scores = query @ key.transpose(-1, -2) / 6**0.5
    scores = scores.masked_fill(~torch.ones(5, 5, dtype=torch.bool).tril(), -torch.inf)
    expected = (scores.softmax(-1) @ value).transpose(1, 2).reshape(2, 5, 24)
    expected = attention.o_proj(expected)
    actual, _ = attention(values)
    torch.testing.assert_close(actual, expected)


def test_hybrid_logits_cache_and_causality():
    torch.manual_seed(11)
    model = NemotronForCausalLM(NemotronConfig.tiny()).eval()
    tokens = torch.randint(0, 32, (2, 8))
    expected = model(tokens)
    first, cache = model(tokens[:, :2], use_cache=True)
    second, cache = model(tokens[:, 2:7], cache=cache, use_cache=True)
    last, cache = model(tokens[:, 7:], cache=cache, use_cache=True)
    torch.testing.assert_close(torch.cat((first, second, last), dim=1), expected, rtol=1e-4, atol=1e-5)
    assert cache.length == 8
    changed = tokens.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % 32
    torch.testing.assert_close(model(changed)[:, :4], expected[:, :4])
    torch.testing.assert_close(model(tokens, logits_to_keep=1), expected[:, -1:])


def test_cached_generation_matches_naive_full_prefix_generation():
    torch.manual_seed(12)
    model = NemotronForCausalLM(NemotronConfig.tiny()).eval()
    tokens = torch.tensor([[1, 4, 9, 3, 5]])
    prefix = tokens.clone()
    expected = []
    with torch.inference_mode():
        for _ in range(4):
            token = model(prefix)[0, -1].argmax()
            expected.append(int(token))
            prefix = torch.cat((prefix, token.reshape(1, 1)), dim=1)
    assert list(generate_ids(model, tokens, 4, eos_token_id=[], prefill_chunk_size=2)) == expected
    assert list(generate_ids(model, tokens, 0)) == []
    with torch.no_grad():
        model.lm_head.weight.zero_()
    assert list(generate_ids(model, tokens, 4, eos_token_id=0)) == []


def test_generation_input_errors():
    model = NemotronForCausalLM(NemotronConfig.tiny())
    with pytest.raises(ValueError, match="one nonempty"):
        list(generate_ids(model, torch.ones(2, 2, dtype=torch.long)))
    with pytest.raises(ValueError, match="context"):
        list(generate_ids(model, torch.ones(1, 127, dtype=torch.long), 4))
    with pytest.raises(ValueError, match="nonnegative"):
        list(generate_ids(model, torch.ones(1, 1, dtype=torch.long), -1))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Metal unavailable")
def test_metal_hybrid_cached_generation(dtype):
    torch.manual_seed(13)
    cpu_model = NemotronForCausalLM(NemotronConfig.tiny()).eval()
    metal_model = NemotronForCausalLM(NemotronConfig.tiny()).eval()
    metal_model.load_state_dict(cpu_model.state_dict())
    metal_model = metal_model.to(device="mps", dtype=dtype)
    tokens = torch.tensor([[1, 3, 5, 7]])
    with torch.inference_mode():
        expected = cpu_model(tokens)
        actual = metal_model(tokens.to("mps"))
        torch.testing.assert_close(actual.cpu(), expected, rtol=0.05, atol=0.05)
        first, cache = metal_model(tokens[:, :2].to("mps"), use_cache=True)
        tail, _ = metal_model(tokens[:, 2:].to("mps"), cache=cache, use_cache=True)
        torch.testing.assert_close(torch.cat((first, tail), 1), actual, rtol=0.05, atol=0.05)
        assert all(torch.isfinite(actual).flatten())
