"""Depth sweeps use small synthetic inputs. No hardware speed thresholds."""

import json
import math
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
from torch import Tensor, nn

from geoloop import evaluate
from geoloop.config import Config
from geoloop.data import copy_batch
from geoloop.train import Trainer


def test_sweep_parity_and_state(anchor_config: Config) -> None:
    trainer = Trainer(anchor_config)
    model = trainer.model
    model.prelude.eval()
    modes = [block.training for block in model.modules()]
    state = deepcopy(model.state_dict())
    rng = torch.get_rng_state()
    seen: list[Tensor] = []

    def record(module: nn.Module, inputs: tuple[Tensor, ...]) -> None:
        assert not module.training and not torch.is_grad_enabled()
        seen.append(inputs[0].clone())

    with model.register_forward_pre_hook(record):
        rows = evaluate.evaluate_sweep(model, anchor_config, 2, depths=[8, 1, 3], warmup=1)
    assert [row.cycles for row in rows] == [8, 1, 3]
    assert len(seen) == 9
    for offset, row in enumerate(rows):
        for i in range(2):
            x, _ = copy_batch(anchor_config, "validation", i, trainer.device)
            assert torch.equal(seen[3 * offset + 1 + i], x)
        single = evaluate.evaluate(model, anchor_config, 2, cycles=row.cycles)
        assert row.targets == single.targets
        assert row.nats == single.nats
        assert row.bits_per_byte == single.bits_per_byte
        assert row.block_evaluations == 2 * (2 + anchor_config.model.core_blocks * row.cycles)
        assert row.peak_cuda_bytes is None
    assert trainer.cursor == 0
    assert torch.equal(torch.get_rng_state(), rng)
    assert [block.training for block in model.modules()] == modes
    torch.testing.assert_close(state, model.state_dict(), rtol=0, atol=0)


def test_sweep_accounting(config: Config) -> None:
    model = Trainer(config).model
    with torch.no_grad():
        model.readout.weight.zero_()
    inputs = torch.ones((2, 8), dtype=torch.long)
    # Uniform logits select byte zero. Only the first scored batch is correct.
    batches = [(inputs, inputs), (inputs, torch.zeros_like(inputs)), (inputs, inputs)]
    clock = [0, 1_000_000, 100_000_000, 103_000_000]
    with (
        patch("geoloop.data.copy_batch", side_effect=batches),
        patch("geoloop.evaluate.perf_counter_ns", side_effect=clock),
        patch.object(model, "forward", wraps=model.forward) as forward,
    ):
        (row,) = evaluate.evaluate_sweep(model, config, batches=2, depths=[4], warmup=3)
    assert forward.call_count == 5
    assert row.targets == 32 and row.correct == 16
    assert row.accuracy == 0.5
    assert row.bits_per_byte == pytest.approx(8)
    assert row.block_evaluations == 20
    assert row.forward_seconds == pytest.approx(0.004)
    assert row.bytes_per_second == pytest.approx(8000)
    assert row.p50_ms == pytest.approx(2)
    assert row.p95_ms == pytest.approx(2.9)


def test_sweep_validation_and_failure(config: Config) -> None:
    model = Trainer(config).model
    for invalid in ([], [1, 1], [-1], [0], [True]):
        with pytest.raises(ValueError, match="depths"):
            evaluate.evaluate_sweep(model, config, depths=invalid)
    with pytest.raises(ValueError, match="warmup"):
        evaluate.evaluate_sweep(model, config, warmup=-1)
    with pytest.raises(ValueError, match="batches"):
        evaluate.evaluate_sweep(model, config, batches=0)
    with (
        patch.object(model, "forward", side_effect=RuntimeError("failure")),
        pytest.raises(RuntimeError, match="failure"),
    ):
        evaluate.evaluate_sweep(model, config, depths=[1], warmup=0)
    assert model.training


def test_sweep_cli(
    config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint = tmp_path / "model.pt"
    Trainer(config).save(checkpoint)
    path = tmp_path / "metrics" / "sweep.jsonl"
    args = ["evaluate", "--checkpoint", str(checkpoint), "--batches", "1", "--sweep"]
    monkeypatch.setattr("sys.argv", [*args, "--warmup", "0", "--jsonl", str(path)])
    evaluate.main()
    records = [json.loads(line) for line in path.read_text().splitlines()]
    assert [r["cycles"] for r in records] == [1, 2, 3, 4, 6, 8, 12, 16]
    assert len(capsys.readouterr().out.splitlines()) == len(records)
    for row in records:
        assert row["checkpoint"] == str(checkpoint) and row["step"] == 0
        assert row["config"]["model"]["norm"] == config.model.norm
        assert row["config"]["model"]["core_update"] == config.model.core_update
        assert row["device"] == "cpu" and row["peak_cuda_bytes"] is None
        assert row["batches"] == 1 and row["warmup"] == 0
        assert row["p50_ms"] == row["p95_ms"]
        assert row["accuracy"] == row["correct"] / row["targets"]
        assert row["bits_per_byte"] == pytest.approx(row["nats"] / (16 * math.log(2)))
        assert row["bytes_per_second"] == pytest.approx(16 / row["forward_seconds"])
    with pytest.raises(SystemExit):
        evaluate.main()
    monkeypatch.setattr("sys.argv", [*args, "4", "2"])
    evaluate.main()
    assert [line.split()[0] for line in capsys.readouterr().out.splitlines()] == [
        "cycles=4",
        "cycles=2",
    ]
    monkeypatch.setattr("sys.argv", [*args, "--cycles", "2"])
    with pytest.raises(SystemExit):
        evaluate.main()


@pytest.mark.gpu
def test_cuda_sweep(anchor_config: Config) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = Trainer(anchor_config, "cuda").model
    rows = evaluate.evaluate_sweep(model, anchor_config, 2, depths=[1, 8], warmup=1)
    for row in rows:
        assert row.peak_cuda_bytes is not None and row.peak_cuda_bytes > 0
        assert 0 < row.p50_ms <= row.p95_ms
        assert 0 < row.bytes_per_second < math.inf
        expected = evaluate.evaluate(model, anchor_config, 2, cycles=row.cycles)
        assert row.bits_per_byte == pytest.approx(expected.bits_per_byte)
    assert model.training
