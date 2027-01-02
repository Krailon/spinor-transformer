"""Depth selection and compatibility across fixed and random training."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from geoloop.config import Config, TrainConfig
from geoloop.data import copy_batch
from geoloop.evaluate import evaluate
from geoloop.loop import training_cycles
from geoloop.train import Trainer


def test_paired_depth_configs() -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    for norm in ("pre", "post"):
        fixed = Config.load(root / f"phase0_copy_{norm}.toml")
        sampled = Config.load(root / f"phase1_random_copy_{norm}.toml")
        assert sampled == replace(
            fixed, training=replace(fixed.training, min_cycles=2, max_cycles=7)
        )
        assert training_cycles(fixed, 0) == fixed.model.cycles == 3
        # Pin the stream so future changes cannot silently invalidate paired comparisons.
        assert [training_cycles(sampled, i) for i in range(8)] == [6, 4, 6, 5, 5, 6, 2, 7]


@pytest.mark.parametrize("low,high", [(None, 7), (2, None), (0, 7), (True, 7), (3, 2), (1, -1)])
def test_invalid_bounds(low: int | None, high: int | None) -> None:
    with pytest.raises(ValueError, match="cycles"):
        TrainConfig(min_cycles=low, max_cycles=high)


def test_depth_replay_and_independence(config: Config) -> None:
    sampled = replace(config, training=replace(config.training, min_cycles=2, max_cycles=7))
    other = replace(sampled, training=replace(sampled.training, seed=42))
    depths = [training_cycles(sampled, i) for i in range(128)]
    assert set(depths) == set(range(2, 8))
    narrow = replace(config, training=replace(config.training, min_cycles=4, max_cycles=5))
    assert {training_cycles(narrow, i) for i in range(32)} == {4, 5}
    assert depths != [training_cycles(other, i) for i in range(128)]
    assert depths[::-1] == [training_cycles(sampled, i) for i in reversed(range(128))]
    for index in range(4):
        original = copy_batch(config, "train", index, torch.device("cpu"))
        torch.testing.assert_close(
            copy_batch(sampled, "train", index, torch.device("cpu")), original
        )


def test_depth_per_microbatch_and_fixed_validation(gradient_config: Config) -> None:
    trainer = Trainer(gradient_config)
    model = trainer.model
    counts: list[int] = []
    tracked: list[int] = []

    def record(block: nn.Module, inputs: tuple[Tensor, ...]) -> None:
        if block is model.prelude:
            counts.append(0)
            tracked.append(0)
        else:
            counts[-1] += 1
            tracked[-1] += int(torch.is_grad_enabled())

    model.prelude.register_forward_pre_hook(record)
    model.core[0].register_forward_pre_hook(record)
    trainer.train_step()
    trainer.train_step()
    before = trainer.cursor
    assert counts == [training_cycles(gradient_config, i) for i in range(before)]
    window = gradient_config.training.gradient_cycles
    assert tracked == [min(n, window) if window is not None else n for n in counts]
    counts.clear()
    tracked.clear()
    evaluate(model, gradient_config, 2, cycles=12)
    evaluate(model, gradient_config, 2)
    assert counts == [12, 12, gradient_config.model.cycles, gradient_config.model.cycles]
    assert tracked == [0] * 4
    assert trainer.cursor == before


@pytest.mark.parametrize("config", ["pre", "post"], indirect=True)
def test_phase0_checkpoint(config: Config, tmp_path: Path) -> None:
    trainer = Trainer(config)
    trainer.train_step()
    path = tmp_path / "phase0.pt"
    trainer.save(path)
    state = torch.load(path, weights_only=True)
    del state["config"]["model"]["anchor_strength"]
    del state["config"]["model"]["core_update"]
    del state["config"]["training"]["min_cycles"]
    del state["config"]["training"]["max_cycles"]
    del state["config"]["training"]["gradient_cycles"]
    del state["config"]["training"]["task"]
    torch.save(state, path)

    restored = Trainer(config)
    restored.resume(path)
    assert restored.train_step() == trainer.train_step()
    if config.model.norm == "post":
        changed = replace(config, model=replace(config.model, core_update="mobius"))
        with pytest.raises(ValueError, match="configuration"):
            Trainer(changed).resume(path)
    random_config = replace(config, training=replace(config.training, min_cycles=2, max_cycles=7))
    with pytest.raises(ValueError, match="configuration"):
        Trainer(random_config).resume(path)
    anchored = replace(config, model=replace(config.model, anchor_strength=0.1))
    with pytest.raises(ValueError, match="configuration"):
        Trainer(anchored).resume(path)
    truncated = replace(config, training=replace(config.training, gradient_cycles=2))
    with pytest.raises(ValueError, match="configuration"):
        Trainer(truncated).resume(path)
