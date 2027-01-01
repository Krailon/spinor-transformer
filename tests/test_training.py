"""Short correctness checks only. All checkpoints live in pytest temporary directories."""

import math
import random
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from torch import nn

from geoloop import evaluate, train
from geoloop.config import Config
from geoloop.data import copy_batch
from geoloop.loop import training_cycles
from geoloop.train import Trainer, lr_factor


def test_schedule() -> None:
    assert lr_factor(0, 1) == lr_factor(1, 1) == 1
    assert lr_factor(0, 100) == pytest.approx(0.2)
    assert lr_factor(4, 100) == 1
    assert lr_factor(99, 100) == pytest.approx(0.1)
    assert all(lr_factor(i, 100) > lr_factor(i + 1, 100) for i in range(4, 99))


def test_learns_fixed_batch(config: Config) -> None:
    settings = replace(config.training, steps=20, accumulation=1, learning_rate=0.01)
    trainer = Trainer(replace(config, training=settings))
    batch = copy_batch(trainer.config, "train", 0, trainer.device)
    with patch("geoloop.train.copy_batch", return_value=batch):
        losses = [trainer.train_step() for _ in range(settings.steps)]
    assert losses[-1] < losses[0] * 0.75
    with pytest.raises(ValueError, match="budget"):
        trainer.train_step()


def test_accumulation_and_clipping_match_one_batch(config: Config) -> None:
    trainer = Trainer(config)
    reference = Trainer(config)
    batches = [
        copy_batch(config, "train", i, trainer.device) for i in range(config.training.accumulation)
    ]
    x, y = (torch.cat(parts) for parts in zip(*batches, strict=True))
    loss = F.cross_entropy(reference.model(x).flatten(0, 1), y.flatten())
    torch.autograd.backward(loss)
    norm = nn.utils.clip_grad_norm_(reference.model.parameters(), config.training.clip_norm)
    assert norm > config.training.clip_norm
    assert trainer.train_step() == pytest.approx(loss.item())
    assert trainer.step == trainer.scheduler.last_epoch == 1
    assert trainer.cursor == config.training.accumulation
    for p, q in zip(trainer.model.parameters(), reference.model.parameters(), strict=True):
        torch.testing.assert_close(p.grad, q.grad, atol=1e-6, rtol=1e-5)


def test_validation_accounting(config: Config) -> None:
    trainer = Trainer(config)
    with torch.no_grad():
        trainer.model.readout.weight.zero_()
    result = evaluate.evaluate(trainer.model, config, 3)
    assert result.targets == 3 * config.training.batch_size * config.model.context
    assert result.bits_per_byte == pytest.approx(8.0)
    assert trainer.model.training and trainer.cursor == 0
    trainer.model.eval()
    assert evaluate.evaluate(trainer.model, config, 3) == result
    assert not trainer.model.training
    with pytest.raises(ValueError, match="batches"):
        evaluate.evaluate(trainer.model, config, 0)


def test_exact_resume(gradient_config: Config, tmp_path: Path) -> None:
    config = gradient_config
    original = Trainer(config)
    path = tmp_path / "run" / "checkpoint.pt"
    original.train_step()
    original.save(path)
    original.train_step()
    original.save(path)
    expected_rng = (random.random(), np.random.random(), torch.rand(1))
    expected_losses = [original.train_step() for _ in range(3)]
    resumed = Trainer(config)
    resumed.resume(path)
    assert resumed.step == 2 and resumed.cursor == 2 * config.training.accumulation
    assert (random.random(), np.random.random(), torch.rand(1)) == expected_rng
    assert [resumed.train_step() for _ in range(3)] == expected_losses
    assert resumed.scheduler.state_dict() == original.scheduler.state_dict()
    torch.testing.assert_close(
        resumed.model.state_dict(), original.model.state_dict(), rtol=0, atol=0
    )
    torch.testing.assert_close(
        resumed.optimizer.state_dict()["state"],
        original.optimizer.state_dict()["state"],
        rtol=0,
        atol=0,
    )


def test_incompatible_resume(config: Config, tmp_path: Path) -> None:
    path = tmp_path / "checkpoint.pt"
    Trainer(config).save(path)
    other = replace(config, training=replace(config.training, seed=42))
    with pytest.raises(ValueError, match="configuration"):
        Trainer(other).resume(path)
    state = torch.load(path, weights_only=True)
    state["cursor"] += 1
    torch.save(state, path)
    with pytest.raises(ValueError, match="cursor"):
        Trainer(config).resume(path)


def test_cli(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tmp_path / "tiny.toml"
    config.write_text(
        "[model]\nwidth=8\nheads=2\nhidden=12\ncontext=8\n[training]\nsteps=1\naccumulation=1\n"
    )
    checkpoint = tmp_path / "tiny.pt"
    args = ["train", "--config", str(config), "--checkpoint", str(checkpoint)]
    monkeypatch.setattr("sys.argv", args)
    train.main()
    assert checkpoint.exists()
    with pytest.raises(SystemExit) as failure:
        train.main()
    assert failure.value.code == 2
    monkeypatch.setattr("sys.argv", [*args, "--resume"])
    train.main()
    monkeypatch.setattr("sys.argv", ["evaluate", "--checkpoint", str(checkpoint), "--cycles", "12"])
    evaluate.main()
    output = capsys.readouterr().out
    assert output.count("step=1") == 1 and "targets=16 bits_per_byte=" in output
    assert "cycles=12" in output


@pytest.mark.gpu
def test_cuda_step_and_resume(gradient_config: Config, tmp_path: Path) -> None:
    config = gradient_config
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    trainer = Trainer(config, "cuda")
    assert math.isfinite(trainer.train_step())
    window = config.training.gradient_cycles
    detached = window is not None and all(
        training_cycles(config, i) > window for i in range(trainer.cursor)
    )
    for name, p in trainer.model.named_parameters():
        if (
            detached
            and not config.model.anchor_strength
            and name.startswith(("embedding.", "prelude."))
        ):
            assert p.grad is None
        else:
            assert p.grad is not None and p.grad.is_cuda and torch.isfinite(p.grad).all()
    path = tmp_path / "cuda.pt"
    trainer.save(path)
    rng = torch.rand(3, device="cuda")
    restored = Trainer(config, "cuda")
    restored.resume(path)
    assert torch.equal(rng, torch.rand(3, device="cuda"))
    assert math.isfinite(restored.train_step())
    assert math.isfinite(evaluate.evaluate(restored.model, config, 1, cycles=8).bits_per_byte)
