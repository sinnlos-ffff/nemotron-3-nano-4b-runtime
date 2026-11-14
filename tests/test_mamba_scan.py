import math

import pytest
import torch

from nemotron.config import MambaConfig
from nemotron.mamba2 import Mamba2


@pytest.mark.parametrize("starting_memory", [0., 10.])
def test_hand_calculated_recurrence(starting_memory):
    config = MambaConfig(hidden_size=2, mamba_num_heads=1, mamba_head_dim=1,
                         n_groups=1, ssm_state_size=1)
    mixer = Mamba2(config)
    with torch.no_grad():
        mixer.A_log.zero_()
        mixer.dt_bias.zero_()
        mixer.D.fill_(0.25)
    initial = torch.full((1, 1, 1, 1), starting_memory)
    outputs, state = mixer.ssm_scan(
        torch.tensor([2., 4.]).reshape(1, 2, 1, 1),
        torch.tensor([3., 5.]).reshape(1, 2, 1, 1),
        torch.tensor([7., 11.]).reshape(1, 2, 1, 1),
        torch.zeros(1, 2, 1), initial,
    )
    first_state = starting_memory / 2 + 6 * math.log(2)
    last_state = starting_memory / 4 + 23 * math.log(2)
    expected = torch.tensor([7 * first_state + 0.5, 11 * last_state + 1.])
    torch.testing.assert_close(outputs, expected.reshape(1, 2, 1, 1))
    torch.testing.assert_close(state, torch.full((1, 1, 1, 1), last_state))
    torch.testing.assert_close(initial, torch.full_like(initial, starting_memory))


def test_groups_are_shared_by_consecutive_heads():
    config = MambaConfig(hidden_size=8, mamba_num_heads=4, mamba_head_dim=2,
                         n_groups=2, ssm_state_size=3)
    mixer = Mamba2(config)
    with torch.no_grad():
        mixer.A_log.zero_()
        mixer.dt_bias.zero_()
        mixer.D.zero_()
    outputs, state = mixer.ssm_scan(
        torch.ones(1, 1, 4, 2),
        torch.tensor([1., 2., 3., 4., 5., 6.]).reshape(1, 1, 2, 3),
        torch.tensor([7., 8., 9., 1., 2., 3.]).reshape(1, 1, 2, 3),
        torch.zeros(1, 1, 4),
    )
    expected = math.log(2) * torch.tensor([50., 50., 32., 32.])
    torch.testing.assert_close(outputs, expected.reshape(1, 1, 4, 1).expand(1, 1, 4, 2))
    assert state.shape == (1, 4, 2, 3)


def test_chunk_continuation_matches_full_scan():
    torch.manual_seed(4)
    mixer = Mamba2(MambaConfig.tiny())
    values = torch.randn(2, 5, 4, 8)
    write = torch.randn(2, 5, 2, 3)
    read = torch.randn(2, 5, 2, 3)
    steps = torch.randn(2, 5, 4)
    full, full_state = mixer.ssm_scan(values, write, read, steps)
    prefix, memory = mixer.ssm_scan(values[:, :2], write[:, :2], read[:, :2], steps[:, :2])
    saved = memory.clone()
    suffix, final_state = mixer.ssm_scan(values[:, 2:], write[:, 2:], read[:, 2:], steps[:, 2:], memory)
    assert full.shape == (2, 5, 4, 8)
    torch.testing.assert_close(torch.cat((prefix, suffix), dim=1), full)
    torch.testing.assert_close(final_state, full_state)
    torch.testing.assert_close(memory, saved)


def test_scan_keeps_fp32_memory_and_gradient_flow():
    torch.manual_seed(5)
    mixer = Mamba2(MambaConfig.tiny())
    values = torch.randn(2, 3, 4, 8, dtype=torch.float16, requires_grad=True)
    write = torch.randn(2, 3, 2, 3, dtype=torch.float16, requires_grad=True)
    read = torch.randn(2, 3, 2, 3, dtype=torch.float16, requires_grad=True)
    steps = torch.randn(2, 3, 4, dtype=torch.float16, requires_grad=True)
    outputs, memory = mixer.ssm_scan(values, write, read, steps)
    assert outputs.dtype == torch.float16
    assert memory.dtype == torch.float32
    reference, reference_state = mixer.ssm_scan(values.float(), write.float(), read.float(), steps.float())
    torch.testing.assert_close(outputs, reference.half())
    torch.testing.assert_close(memory, reference_state)
    (outputs.float().square().mean() + memory.square().mean()).backward()
    for value in (values, write, read, steps, mixer.A_log, mixer.D, mixer.dt_bias):
        assert value.grad is not None
        assert torch.isfinite(value.grad).all()
