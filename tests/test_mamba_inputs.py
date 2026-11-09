from dataclasses import replace

import pytest
import torch
from torch.nn import functional as functional

from nemotron.config import MambaConfig
from nemotron.mamba2 import Mamba2


def test_branch_order_shapes_and_bypasses():
    mixer = Mamba2(replace(MambaConfig.tiny(), use_bias=True))
    with torch.no_grad():
        mixer.in_proj.weight.zero_()
        mixer.in_proj.bias.copy_(torch.arange(80, dtype=torch.float32) / 80)
        mixer.conv1d.weight.zero_()
        mixer.conv1d.weight[:, 0, -1] = 1
        mixer.conv1d.bias.zero_()
    gate, values, write, read, raw_dt = mixer.prepare_inputs(torch.zeros(2, 5, 16))
    expected = (
        (gate, (2, 5, 32), torch.arange(0, 32) / 80),
        (values, (2, 5, 4, 8), functional.silu(torch.arange(32, 64) / 80)),
        (write, (2, 5, 2, 3), functional.silu(torch.arange(64, 70) / 80)),
        (read, (2, 5, 2, 3), functional.silu(torch.arange(70, 76) / 80)),
        (raw_dt, (2, 5, 4), torch.arange(76, 80) / 80),
    )
    for actual, shape, channels in expected:
        assert tuple(actual.shape) == shape
        torch.testing.assert_close(actual.reshape(2, 5, -1), channels.expand(2, 5, -1))


@pytest.mark.parametrize("length", [1, 3, 7])
def test_causal_kernel_alignment_and_bias(length):
    mixer = Mamba2(MambaConfig.tiny())
    with torch.no_grad():
        mixer.in_proj.weight.zero_()
        mixer.in_proj.weight[32, 0] = 1
        mixer.conv1d.weight.zero_()
        mixer.conv1d.weight[0, 0].copy_(torch.tensor([1., 2., 3., 4.]))
        mixer.conv1d.bias.fill_(0.25)
    inputs = torch.zeros(1, length, 16)
    inputs[0, :, 0] = torch.arange(1, length + 1, dtype=torch.float32)
    _, values, _, _, _ = mixer.prepare_inputs(inputs)
    assert values.shape == (1, length, 4, 8)
    expected = functional.silu(torch.tensor([4., 11., 20., 30., 40., 50., 60.])[:length] + 0.25)
    torch.testing.assert_close(values[0, :, 0, 0], expected)


def test_future_tokens_cannot_change_prefix():
    torch.manual_seed(3)
    mixer = Mamba2(MambaConfig.tiny())
    original = torch.randn(2, 7, 16)
    changed = original.clone()
    changed[:, 3:] += 10
    for before, after in zip(mixer.prepare_inputs(original), mixer.prepare_inputs(changed)):
        torch.testing.assert_close(before[:, :3], after[:, :3])
