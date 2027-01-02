"""Small, deterministic fixtures."""

from collections.abc import Iterator
from dataclasses import replace

import pytest
import torch

from geoloop.config import Config, CoreUpdate, ModelConfig, Norm, TrainConfig


@pytest.fixture(scope="session", autouse=True)
def one_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(params=["pre", "post", "clipped", "mobius"])
def config(request: pytest.FixtureRequest) -> Config:
    torch.manual_seed(17)
    norm: Norm = "pre" if request.param == "pre" else "post"
    update: CoreUpdate = request.param if request.param in ("clipped", "mobius") else "normalized"
    return Config(
        ModelConfig(norm=norm, core_update=update, width=16, heads=2, hidden=24, context=8),
        TrainConfig(batch_size=2, accumulation=2, steps=6, delay=4),
    )


@pytest.fixture(params=[0.0, 0.1], ids=["unanchored", "anchored"])
def anchor_config(config: Config, request: pytest.FixtureRequest) -> Config:
    return replace(config, model=replace(config.model, anchor_strength=request.param))


@pytest.fixture(params=["fixed", "random"])
def depth_config(anchor_config: Config, request: pytest.FixtureRequest) -> Config:
    if request.param == "fixed":
        return anchor_config
    return replace(
        anchor_config, training=replace(anchor_config.training, min_cycles=2, max_cycles=7)
    )


@pytest.fixture(params=[None, 2], ids=["full", "truncated"])
def gradient_config(depth_config: Config, request: pytest.FixtureRequest) -> Config:
    return replace(
        depth_config, training=replace(depth_config.training, gradient_cycles=request.param)
    )
