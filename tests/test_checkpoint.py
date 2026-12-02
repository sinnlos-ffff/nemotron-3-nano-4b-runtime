from dataclasses import asdict
import json

import pytest
import torch
from safetensors.torch import save_file

from nemotron.checkpoint import load_checkpoint
from nemotron.config import NemotronConfig
from nemotron.model import NemotronForCausalLM


def write_checkpoint(directory, sharded=False):
    torch.manual_seed(14)
    config = NemotronConfig.tiny()
    model = NemotronForCausalLM(config).eval()
    (directory / "config.json").write_text(json.dumps(asdict(config)))
    weights = model.state_dict()
    if sharded:
        keys = list(weights)
        halves = (keys[:len(keys) // 2], keys[len(keys) // 2:])
        weight_map = {}
        for index, names in enumerate(halves):
            filename = f"model-{index}.safetensors"
            save_file({name: weights[name] for name in names}, directory / filename)
            weight_map.update({name: filename for name in names})
        (directory / "model.safetensors.index.json").write_text(json.dumps({"weight_map": weight_map}))
    else:
        save_file(weights, directory / "model.safetensors")
    return model


@pytest.mark.parametrize("sharded", [False, True])
def test_strict_loading_roundtrip(tmp_path, sharded):
    original = write_checkpoint(tmp_path, sharded)
    loaded = load_checkpoint(tmp_path, dtype=torch.float32)
    tokens = torch.tensor([[1, 3, 4, 6]])
    torch.testing.assert_close(loaded(tokens), original(tokens))
    assert not loaded.training
    assert all(not parameter.is_meta and not parameter.requires_grad for parameter in loaded.parameters())


@pytest.mark.parametrize("problem", ["missing", "unexpected", "shape"])
def test_loading_rejects_bad_weights(tmp_path, problem):
    model = write_checkpoint(tmp_path)
    weights = model.state_dict()
    if problem == "missing":
        del weights["lm_head.weight"]
    elif problem == "unexpected":
        weights["surprise"] = torch.ones(1)
    else:
        weights["lm_head.weight"] = torch.ones(2, 2)
    save_file(weights, tmp_path / "model.safetensors")
    with pytest.raises(ValueError, match={"missing": "Missing", "unexpected": "Unexpected", "shape": "Shape"}[problem]):
        load_checkpoint(tmp_path)


def test_model_config_rejects_incompatible_architecture():
    config = asdict(NemotronConfig.tiny())
    config["mlp_hidden_act"] = "silu"
    with pytest.raises(ValueError, match="mlp_hidden_act"):
        NemotronConfig.from_dict(config)
    config.pop("mlp_hidden_act")
    config["num_hidden_layers"] = 5
    with pytest.raises(ValueError, match="pattern"):
        NemotronConfig.from_dict(config)
