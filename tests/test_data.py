from dataclasses import asdict, replace
from pathlib import Path

import pytest
import torch

from geoloop.config import Config, ModelConfig, TrainConfig
from geoloop.data import copy_batch


def test_pilot_configs_differ_only_by_norm() -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    pre = Config.load(root / "phase0_copy_pre.toml")
    post = Config.load(root / "phase0_copy_post.toml")
    assert pre == Config(ModelConfig(), TrainConfig())
    assert post == replace(pre, model=replace(pre.model, norm="post"))
    assert Config.from_dict(asdict(post)) == post


@pytest.mark.parametrize(
    "key,value",
    [
        ("width", 15),
        ("heads", 0),
        ("width", 12),
        ("context", 0),
        ("hidden", -1),
        ("norm", "spin"),
        ("cycles", False),
        ("core_blocks", 0),
        ("unknown", 1),
    ],
)
def test_invalid_model_settings(key: str, value: object) -> None:
    with pytest.raises(ValueError):
        Config.from_dict({"model": {key: value}, "training": {}})


@pytest.mark.parametrize(
    "key,value",
    [
        ("batch_size", 0),
        ("steps", -1),
        ("seed", -1),
        ("learning_rate", float("nan")),
        ("delay", 513),
        ("accumulation", 0),
        ("clip_norm", 0),
        ("weight_decay", -1),
    ],
)
def test_invalid_training_settings(key: str, value: object) -> None:
    with pytest.raises(ValueError):
        Config.from_dict({"model": {}, "training": {key: value}})


def test_copy_batches(config: Config) -> None:
    cpu = torch.device("cpu")
    x, y = copy_batch(config, "train", 3, cpu)
    assert x.shape == y.shape == (config.training.batch_size, config.model.context)
    assert x.dtype == y.dtype == torch.long
    assert x.min() >= 0 and x.max() < 256
    assert torch.equal(x[:, 1:], y[:, :-1])
    delay = config.training.delay
    assert torch.equal(x[:, : -delay + 1], y[:, delay - 1 :])
    assert not torch.equal(x, copy_batch(config, "train", 4, cpu)[0])
    assert not torch.equal(x, copy_batch(config, "validation", 3, cpu)[0])
    assert torch.equal(x, copy_batch(config, "train", 3, cpu)[0])
