"""Behavioral experiments described in Exercise 05."""

import copy
import math

import torch

from nemotron.config import MambaConfig
from nemotron.mamba2 import Mamba2


def scan_inputs():
    torch.manual_seed(20)
    return (torch.randn(2, 3, 4, 8), torch.randn(2, 3, 2, 3),
            torch.randn(2, 3, 2, 3), torch.randn(2, 3, 4))


def test_zero_write_leaves_only_direct_path():
    mixer = Mamba2(MambaConfig.tiny())
    values, write, read, steps = scan_inputs()
    with torch.no_grad():
        mixer.D.fill_(0.25)
    outputs, state = mixer.ssm_scan(values, torch.zeros_like(write), read, steps)
    torch.testing.assert_close(outputs, 0.25 * values)
    torch.testing.assert_close(state, torch.zeros_like(state))


def test_changing_read_vectors_does_not_change_memory():
    mixer = Mamba2(MambaConfig.tiny())
    values, write, read, steps = [torch.ones_like(value) for value in scan_inputs()]
    with torch.no_grad():
        mixer.A_log.zero_()
        mixer.dt_bias.zero_()
        mixer.D.zero_()
    first, first_state = mixer.ssm_scan(values, write, torch.zeros_like(read), steps * 0)
    second, second_state = mixer.ssm_scan(values, write, read, steps * 0)
    torch.testing.assert_close(first_state, second_state)
    torch.testing.assert_close(first, torch.zeros_like(first))
    assert (second > 0).all()


def test_larger_time_steps_decay_existing_memory_faster():
    mixer = Mamba2(MambaConfig.tiny())
    values, write, read, steps = scan_inputs()
    initial = torch.ones(2, 4, 8, 3)
    with torch.no_grad():
        mixer.A_log.zero_()
        mixer.dt_bias.zero_()
        mixer.D.zero_()
    states = []
    for raw_step in (-4., 2.):
        _, state = mixer.ssm_scan(torch.zeros_like(values), torch.zeros_like(write),
                                  torch.ones_like(read), torch.full_like(steps, raw_step), initial)
        expected = math.exp(-3 * math.log1p(math.exp(raw_step)))
        torch.testing.assert_close(state, torch.full_like(state, expected))
        states.append(state)
    assert (states[0] > states[1]).all()
    torch.testing.assert_close(initial, torch.ones_like(initial))


def test_half_parameters_use_fp32_scan_arithmetic():
    half_model = Mamba2(MambaConfig.tiny()).half()
    reference_model = copy.deepcopy(half_model).float()
    inputs = [value.half() * 0.1 for value in scan_inputs()]
    outputs, state = half_model.ssm_scan(*inputs)
    expected, expected_state = reference_model.ssm_scan(*(value.float() for value in inputs))
    assert all(parameter.dtype == torch.float16 for parameter in half_model.parameters())
    assert outputs.dtype == torch.float16
    assert state.dtype == torch.float32
    assert torch.isfinite(outputs).all() and torch.isfinite(state).all()
    torch.testing.assert_close(state, expected_state, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(outputs, expected.half(), rtol=1e-3, atol=1e-3)
