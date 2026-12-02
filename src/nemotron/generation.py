"""Greedy batch-one decoding with bounded prefill and hybrid caches."""

from collections.abc import Iterator

import torch
from torch import Tensor

from .model import NemotronForCausalLM


@torch.inference_mode()
def generate_ids(
    model: NemotronForCausalLM, input_ids: Tensor, max_new_tokens: int = 32,
    eos_token_id: int | list[int] | None = None, prefill_chunk_size: int = 32,
) -> Iterator[int]:
    if input_ids.ndim != 2 or input_ids.shape[0] != 1 or input_ids.shape[1] == 0:
        raise ValueError("Generation expects one nonempty, unpadded prompt")
    if max_new_tokens < 0 or prefill_chunk_size <= 0:
        raise ValueError("max_new_tokens must be nonnegative and prefill_chunk_size positive")
    if input_ids.shape[1] + max_new_tokens > model.config.max_position_embeddings:
        raise ValueError("Prompt plus generation exceeds the configured context length")
    if max_new_tokens == 0:
        return
    eos = model.config.eos_token_id if eos_token_id is None else eos_token_id
    stop_ids = {eos} if isinstance(eos, int) else set(eos)
    cache = None
    with torch.inference_mode():
        for start in range(0, input_ids.shape[1], prefill_chunk_size):
            logits, cache = model(input_ids[:, start:start + prefill_chunk_size],
                                  cache=cache, use_cache=True, logits_to_keep=1)
        for index in range(max_new_tokens):
            if not torch.isfinite(logits).all().item():
                raise FloatingPointError("Nonfinite logits; try bfloat16 or float32")
            token = int(logits[0, -1].argmax().item())
            if token in stop_ids:
                return
            yield token
            if index + 1 < max_new_tokens:
                next_ids = torch.tensor([[token]], device=input_ids.device, dtype=torch.long)
                logits, cache = model(next_ids, cache=cache, use_cache=True, logits_to_keep=1)
