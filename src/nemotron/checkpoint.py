"""Strict safetensors loading without allocating a second complete model."""

import json
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from safetensors import safe_open
from torch import nn

from .config import MODEL_ID, MODEL_REVISION, NemotronConfig
from .model import NemotronForCausalLM


def download_checkpoint(destination: str | Path, revision: str = MODEL_REVISION) -> Path:
    destination = Path(destination)
    snapshot_download(
        repo_id=MODEL_ID, revision=revision, local_dir=destination,
        allow_patterns=["config.json", "generation_config.json", "*.safetensors",
                        "*.safetensors.index.json", "tokenizer*", "special_tokens_map.json",
                        "chat_template.jinja"],
    )
    (destination / "checkpoint_revision.json").write_text(
        json.dumps({"model_id": MODEL_ID, "revision": revision}, indent=2) + "\n",
    )
    return destination


def checkpoint_files(directory: Path) -> tuple[list[Path], dict[str, str] | None]:
    index = directory / "model.safetensors.index.json"
    if index.exists():
        weight_map = json.loads(index.read_text())["weight_map"]
        files = [directory / name for name in sorted(set(weight_map.values()))]
    else:
        weight_map = None
        files = [directory / "model.safetensors"]
    root = directory.resolve()
    if not files or any(not path.resolve().is_relative_to(root) for path in files):
        raise ValueError("Checkpoint index contains an invalid file path")
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Missing checkpoint file: {path}")
    return files, weight_map


def memory_estimate(model: NemotronForCausalLM, dtype: torch.dtype, tokens: int = 256) -> int:
    element_size = torch.empty((), dtype=dtype).element_size()
    weights = sum(parameter.numel() for parameter in model.parameters()) * element_size
    config = model.config
    memory = config.hybrid_override_pattern.count("M") * (
        config.inner_size * config.ssm_state_size * 4 + config.conv_dim * config.conv_kernel * element_size
    )
    attention = config.hybrid_override_pattern.count("*") * (
        2 * tokens * config.num_key_value_heads * config.attention_head_dim * element_size
    )
    return weights + memory + attention + 512 * 2**20


def load_checkpoint(
    directory: str | Path, device: str | torch.device = "cpu",
    dtype: torch.dtype = torch.bfloat16, context_tokens: int = 256,
) -> NemotronForCausalLM:
    directory = Path(directory)
    device = torch.device(device)
    if device.type not in ("cpu", "mps"):
        raise ValueError("Supported devices are cpu and mps")
    if dtype not in (torch.float32, torch.float16, torch.bfloat16):
        raise ValueError("Use float32, float16, or bfloat16")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Metal is not available to this PyTorch process")
    config = NemotronConfig.from_json(directory / "config.json")
    if config.tie_word_embeddings:
        raise ValueError("This loader targets the untied Nemotron 3 Nano 4B checkpoint")
    with torch.device("meta"):
        model = NemotronForCausalLM(config)
    expected = model.state_dict()
    files, weight_map = checkpoint_files(directory)
    found = {}
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                if name in found:
                    raise ValueError(f"Duplicate checkpoint tensor: {name}")
                if name not in expected:
                    raise ValueError(f"Unexpected checkpoint tensor: {name}")
                tensor = tensors.get_slice(name)
                if tuple(tensor.get_shape()) != tuple(expected[name].shape):
                    raise ValueError(f"Shape mismatch for {name}: {tensor.get_shape()} vs {tuple(expected[name].shape)}")
                if tensor.get_dtype() not in ("BF16", "F16", "F32"):
                    raise ValueError(f"Unsupported checkpoint dtype for {name}: {tensor.get_dtype()}")
                if weight_map is not None and weight_map.get(name) != str(path.relative_to(directory)):
                    raise ValueError(f"Checkpoint index disagrees with file for {name}")
                found[name] = path
    missing = set(expected) - set(found)
    if missing:
        raise ValueError(f"Missing checkpoint tensors: {sorted(missing)}")
    if weight_map is not None and set(weight_map) != set(found):
        raise ValueError("Checkpoint index keys disagree with tensor keys")
    if device.type == "mps":
        required = memory_estimate(model, dtype, context_tokens)
        recommended = torch.mps.recommended_max_memory()
        if required > recommended:
            raise MemoryError(
                f"Estimated minimum memory {required / 2**30:.2f} GiB exceeds Metal's "
                f"recommended {recommended / 2**30:.2f} GiB; use a 16-bit dtype or CPU."
            )
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as tensors:
            for name in tensors.keys():
                parameter_dtype = torch.float32 if name.endswith((".A_log", ".dt_bias", ".D")) else dtype
                tensor = tensors.get_tensor(name).to(device=device, dtype=parameter_dtype)
                parent_name, parameter_name = name.rsplit(".", 1)
                setattr(model.get_submodule(parent_name), parameter_name, nn.Parameter(tensor, requires_grad=False))
        if device.type == "mps":
            torch.mps.synchronize()
    if any(parameter.is_meta for parameter in model.parameters()):
        raise RuntimeError("Checkpoint loading left uninitialized parameters")
    return model.eval()
