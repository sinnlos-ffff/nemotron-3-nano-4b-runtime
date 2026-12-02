"""Pure PyTorch Mamba-2 with sequential recurrence and cached decoding."""

from dataclasses import dataclass
import torch
from torch import Tensor, nn

from .config import MambaConfig


@dataclass
class MambaState:
    """conv: [batch, conv_dim, kernel]; ssm: [batch, heads, head_dim, state]."""

    conv: Tensor
    ssm: Tensor


class GatedRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, group_size: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.group_size = group_size
        self.eps = eps

    def forward(self, hidden_states: Tensor, gate: Tensor) -> Tensor:
        original_dtype = hidden_states.dtype
        gated = hidden_states.float() * nn.functional.silu(gate.float())
        grouped = gated.reshape(*gated.shape[:-1], -1, self.group_size)
        normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + self.eps)
        return (normalized.reshape_as(gated) * self.weight.float()).to(original_dtype)


class Mamba2(nn.Module):
    def __init__(self, config: MambaConfig):
        super().__init__()
        self.config = config

        # Transformations

        self.in_proj = nn.Linear(
            in_features=config.hidden_size,
            out_features=config.projection_size,
            bias=config.use_bias
        )
        # Depthwise causal convolution
        self.conv1d = nn.Conv1d(
            in_channels=config.conv_dim,
            out_channels=config.conv_dim,
            kernel_size=config.conv_kernel,
            groups=config.conv_dim,
            padding=config.conv_kernel - 1,
            bias=config.use_conv_bias
        )
        self.out_proj = nn.Linear(
            in_features=config.inner_size,
            out_features=config.hidden_size,
            bias=config.use_bias
        )

        # Per-head parameters
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, config.mamba_num_heads + 1, dtype=torch.float32))
        )
        self.D = nn.Parameter(torch.ones(config.mamba_num_heads, dtype=torch.float32))
        self.dt_bias = nn.Parameter(torch.ones(config.mamba_num_heads, dtype=torch.float32))

        self.norm = GatedRMSNorm(
            hidden_size=config.inner_size,
            group_size=config.inner_size // config.n_groups,
            eps=config.layer_norm_epsilon
        )

    def prepare_inputs(self, hidden_states: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Return gate, x, B, C, raw_dt after projection and causal convolution."""
        batch_size, seq_len, _ = hidden_states.shape
        inner_size = self.config.inner_size
        conv_dim = self.config.conv_dim
        n_groups = self.config.n_groups
        ssm_state_size = self.config.ssm_state_size
        mamba_num_heads = self.config.mamba_num_heads
        mamba_head_dim = self.config.mamba_head_dim


        projection= self.in_proj(hidden_states)
        gate, xBC, raw_dt = Tensor.split(
            projection,
            [inner_size, conv_dim, mamba_num_heads],
            dim = -1
        )

        convolved = self.conv1d(xBC.transpose(1,2))
        convolved = convolved[:,:,:seq_len]
        convolved = nn.functional.silu(convolved).transpose(1,2)

        B_inner_size = n_groups * ssm_state_size
        x, B, C = Tensor.split(
            convolved,
            [inner_size, B_inner_size, B_inner_size],
            dim=-1
        )
        x = x.reshape(batch_size, seq_len, mamba_num_heads, mamba_head_dim)
        B = B.reshape(batch_size, seq_len, n_groups, ssm_state_size)
        C = C.reshape(batch_size, seq_len, n_groups, ssm_state_size)

        return gate, x, B, C, raw_dt



    def ssm_scan(
        self,
        x: Tensor,
        B: Tensor,
        C: Tensor,
        raw_dt: Tensor,
        initial_state: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Return per-head SSM outputs and the final FP32 memory state."""
        batch_size, seq_len, num_heads, head_dim = x.shape
        _ ,_, n_groups, state_size = B.shape
        original_dtype = x.dtype
        if initial_state is None:
            initial_state = torch.zeros(
                (batch_size, num_heads, head_dim, state_size),
                device=x.device,
                dtype=torch.float32
            )
        else:
            initial_state = initial_state.to(torch.float32)

        x = x.to(dtype=torch.float32)
        B = B.to(dtype=torch.float32)
        C = C.to(dtype=torch.float32)
        raw_dt = raw_dt.to(dtype=torch.float32)

        dt = nn.functional.softplus(raw_dt + self.dt_bias.to(dtype=torch.float32))
        A = -torch.exp(self.A_log.to(dtype=torch.float32)) # per head

        repeat = num_heads // n_groups
        B = B.repeat_interleave(repeat, dim=2)
        C = C.repeat_interleave(repeat, dim=2)
        D = self.D.to(dtype=torch.float32)

        state = initial_state
        collected = []

        for t in range(seq_len):
            decay = torch.exp(dt[:,t,:] * A)
            x_t = x[:,t,:,:,None]
            state = (decay[:,:,None,None] * state) + (dt[:,t,:, None, None] * x_t * B[:,t,:,None,:])

            state_sum = torch.sum(C[:,t,:,None] * state, dim=-1) + D[:,None] * x_t.squeeze(-1)
            collected.append(state_sum)

        outputs = torch.stack(collected, dim=1)
        outputs = outputs.to(dtype=original_dtype)

        return outputs, state

    def forward(self, hidden_states: Tensor) -> Tensor:
        gate, values, write, read, raw_dt = self.prepare_inputs(hidden_states)
        output, _ = self.ssm_scan(values, write, read, raw_dt)
        return self.out_proj(self.norm(output.flatten(2), gate))

    def forward_cached(
        self, hidden_states: Tensor, state: MambaState | None = None,
    ) -> tuple[Tensor, MambaState]:
        batch_size, seq_len, _ = hidden_states.shape
        config = self.config
        gate, packed, raw_dt = self.in_proj(hidden_states).split(
            [config.inner_size, config.conv_dim, config.mamba_num_heads], dim=-1,
        )
        packed = packed.transpose(1, 2)
        if state is None:
            history = nn.functional.pad(packed, (config.conv_kernel - 1, 0))
        else:
            previous = state.conv[..., -(config.conv_kernel - 1):] if config.conv_kernel > 1 else state.conv[..., :0]
            history = torch.cat((previous, packed), dim=-1)
        convolved = nn.functional.conv1d(
            history, self.conv1d.weight, self.conv1d.bias, groups=config.conv_dim,
        )
        convolved = nn.functional.silu(convolved).transpose(1, 2)
        values, write, read = convolved.split(
            [config.inner_size, config.n_groups * config.ssm_state_size,
             config.n_groups * config.ssm_state_size], dim=-1,
        )
        output, memory = self.ssm_scan(
            values.reshape(batch_size, seq_len, config.mamba_num_heads, config.mamba_head_dim),
            write.reshape(batch_size, seq_len, config.n_groups, config.ssm_state_size),
            read.reshape(batch_size, seq_len, config.n_groups, config.ssm_state_size),
            raw_dt, None if state is None else state.ssm,
        )
        conv_state = nn.functional.pad(history, (max(0, config.conv_kernel - history.shape[-1]), 0))
        conv_state = conv_state[..., -config.conv_kernel:].contiguous()
        return self.out_proj(self.norm(output.flatten(2), gate)), MambaState(conv_state, memory)

    def step(self, hidden_states: Tensor, state: MambaState) -> tuple[Tensor, MambaState]:
        if hidden_states.shape[1] != 1:
            raise ValueError("step expects exactly one token")
        return self.forward_cached(hidden_states, state)
