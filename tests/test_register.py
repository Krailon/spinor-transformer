"""Register tracking uses one query target per write history."""

import json
import math
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import Tensor, nn

from geoloop import evaluate
from geoloop.config import REGISTER_LENGTHS, Config
from geoloop.data import register_batch, task_batch
from geoloop.train import Trainer


@pytest.fixture
def register_config(config: Config) -> Config:
    return Config(
        replace(config.model, context=257, anchor_strength=0.1),
        replace(config.training, task="register", min_cycles=2, max_cycles=7, gradient_cycles=2),
    )


def test_register_settings() -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    for norm in ("pre", "post"):
        base = Config.load(root / f"phase1_random_anchor_truncated_copy_{norm}.toml")
        register = Config.load(root / f"phase1_random_anchor_truncated_register_{norm}.toml")
        assert base.training.task == "copy"
        assert register == replace(base, training=replace(base.training, task="register"))
    with pytest.raises(ValueError, match="context"):
        replace(register, model=replace(register.model, context=256))
    with pytest.raises(ValueError, match="task"):
        Config.from_dict({"model": {}, "training": {"task": "unknown"}})
    with pytest.raises(ValueError, match="commands"):
        task_batch(base, "validation", 0, torch.device("cpu"), commands=8)
    with pytest.raises(ValueError, match="commands"):
        register_batch(register, "validation", 0, torch.device("cpu"), commands=12)


def test_programs_and_splits(register_config: Config) -> None:
    cpu = torch.device("cpu")
    lengths: set[int] = set()
    queries: set[int] = set()
    for index in range(128):
        validation = index < len(REGISTER_LENGTHS)
        commands = REGISTER_LENGTHS[index] if validation else None
        x, y = task_batch(
            register_config, "validation" if validation else "train", index, cpu, commands=commands
        )
        assert x.dtype == y.dtype == torch.long
        assert x.shape[0] == y.numel() == register_config.training.batch_size
        n = (x.shape[1] - 1) // 2
        if validation:
            assert n == commands
        else:
            lengths.add(n)
        for prompt, answer in zip(x.tolist(), y.tolist(), strict=True):
            history = bytes(prompt[:-1])
            assert (sha256(history).digest()[0] < 128) == validation
            # Independent interpreter using just the encoded bytes.
            registers: list[list[int]] = [[], [], [], []]
            for address, value in zip(history[::2], history[1::2], strict=True):
                assert 16 <= address < 20 and 0 <= value < 16
                registers[address - 16].append(value)
            query = prompt[-1] - 32
            assert 0 <= query < 4 and all(registers)
            queries.add(query)
            assert len(registers[query]) >= 2
            assert registers[query][-2] != answer == registers[query][-1]
    assert min(lengths) == 8 and max(lengths) == 32
    assert queries == set(range(4))
    first = register_batch(register_config, "train", 0, cpu)
    register_batch(register_config, "validation", 9, cpu, commands=128)
    torch.testing.assert_close(first, register_batch(register_config, "train", 0, cpu))


def test_answer_only_gradients_and_causality(register_config: Config) -> None:
    trainer = Trainer(register_config)
    outputs: list[Tensor] = []

    def capture(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        output.retain_grad()
        outputs.append(output)

    with trainer.model.register_forward_hook(capture):
        assert math.isfinite(trainer.train_step())
    assert len(outputs) == register_config.training.accumulation
    for logits in outputs:
        grad = logits.grad
        assert grad is not None and torch.isfinite(grad).all()
        assert grad[:, :-1].count_nonzero() == 0
        assert (grad[:, -1].abs().sum(-1) > 0).all()

    x, _ = task_batch(register_config, "validation", 0, trainer.device, commands=8)
    changed = x.clone()
    changed[:, -1] = 32 + (x[:, -1] + 1) % 4
    torch.testing.assert_close(trainer.model(x)[:, :-1], trainer.model(changed)[:, :-1])


def test_exact_match_and_sweep(register_config: Config) -> None:
    trainer = Trainer(register_config)
    model = trainer.model
    with torch.no_grad():
        model.readout.weight.zero_()
    inputs = torch.zeros((2, 17), dtype=torch.long)
    with patch("geoloop.evaluate.task_batch", return_value=(inputs, torch.tensor([0, 1]))):
        result = evaluate.evaluate(model, register_config, 1, commands=8)
    assert result.accuracy == 0.5 and result.targets == 2
    assert result.mean_loss == pytest.approx(math.log(256))

    rows = evaluate.evaluate_sweep(model, register_config, 1, depths=[1, 3], warmup=0)
    assert [(row.commands, row.cycles) for row in rows] == [
        (n, depth) for n in (8, 16, 32, 64, 128) for depth in (1, 3)
    ]
    for row in rows:
        assert row.targets == 2 and row.bits_per_byte == pytest.approx(8.0)
        assert row.forward_seconds > 0
        assert (
            row.correct
            == evaluate.evaluate(
                model, register_config, 1, cycles=row.cycles, commands=row.commands
            ).correct
        )


def test_register_resume(register_config: Config, tmp_path: Path) -> None:
    path = tmp_path / "state.pt"
    trainer = Trainer(register_config)
    trainer.train_step()
    trainer.save(path)
    loss = trainer.train_step()
    resumed = Trainer(register_config)
    resumed.resume(path)
    assert resumed.train_step() == loss
    torch.testing.assert_close(
        trainer.model.state_dict(), resumed.model.state_dict(), rtol=0, atol=0
    )
    copy = replace(register_config, training=replace(register_config.training, task="copy"))
    with pytest.raises(ValueError, match="configuration"):
        Trainer(copy).resume(path)


def test_register_cli(
    register_config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint = tmp_path / "register.pt"
    Trainer(register_config).save(checkpoint)
    args = ["evaluate", "--checkpoint", str(checkpoint)]
    monkeypatch.setattr("sys.argv", args)
    evaluate.main()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 5 and all("exact_match=" in line for line in lines)
    output = tmp_path / "sweep.jsonl"
    monkeypatch.setattr(
        "sys.argv",
        [
            *args,
            "--commands",
            "64",
            "--sweep",
            "1",
            "2",
            "--warmup",
            "0",
            "--batches",
            "1",
            "--jsonl",
            str(output),
        ],
    )
    evaluate.main()
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert [r["cycles"] for r in rows] == [1, 2]
    for row in rows:
        assert row["commands"] == 64 and row["targets"] == 2
        assert row["exact_match"] == row["correct"] / 2
        assert row["nats_per_answer"] == row["nats"] / 2
        assert row["answers_per_second"] == pytest.approx(2 / row["forward_seconds"])


@pytest.mark.gpu
def test_register_cuda(register_config: Config) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    trainer = Trainer(register_config, "cuda")
    assert math.isfinite(trainer.train_step())
    rows = evaluate.evaluate_sweep(trainer.model, register_config, 1, depths=[1, 4], warmup=1)
    assert len(rows) == 10
    for row in rows:
        assert row.targets == 2 and 0 <= row.accuracy <= 1
        assert math.isfinite(row.mean_loss) and row.peak_cuda_bytes
