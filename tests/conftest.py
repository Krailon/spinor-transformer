"""Small, deterministic Phase 0 fixtures."""

from collections.abc import Iterator

import pytest
import torch

from geoloop.config import Config, ModelConfig, TrainConfig


@pytest.fixture(scope="session", autouse=True)
def one_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(params=["pre", "post"])
def config(request: pytest.FixtureRequest) -> Config:
    torch.manual_seed(17)
    return Config(
        ModelConfig(norm=request.param, width=16, heads=2, hidden=24, context=8),
        TrainConfig(batch_size=2, accumulation=2, steps=6, delay=4),
    )
