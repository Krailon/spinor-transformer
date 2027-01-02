"""Geometry diagnostics observe cycles without changing the optimization or timing path."""

import json
import math
from collections.abc import Iterable
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from geoloop import evaluate, train
from geoloop.config import Config, CoreUpdate, ModelConfig, Task, TrainConfig
from geoloop.diagnostics import CycleTrace, diagnostic_log
from geoloop.model import LoopedTransformer
from geoloop.train import Trainer


def test_oscillation_and_drift() -> None:
    trace = CycleTrace()
    start = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], dtype=torch.float64)
    trace.start(start)
    trace.end_cycle(-start * torch.tensor([[[1.5], [1.0]]]), spherical=True)
    trace.end_cycle(start, spherical=True)
    trace.end_cycle(start, spherical=True)
    first, second, third = trace.rows
    assert first["mean_norm_drift"] == 0.25 and first["max_norm_drift"] == 0.5
    assert first["angular_step"] == 2 and first["anchor_alignment"] == -1
    assert first["two_cycle_distance"] is None
    assert second["two_cycle_distance"] == 0 and second["angular_step"] == 2
    assert second["anchor_alignment"] == 1 and second["max_norm_drift"] == 0
    assert third["angular_step"] == 0 and third["two_cycle_distance"] == 2
    assert all(row["saturation"] is None for row in trace.rows)


def test_saturation_across_substeps() -> None:
    trace = CycleTrace()
    state = torch.tensor([[[1.0, 0.0]]], dtype=torch.float64)
    trace.start(state)
    trace.displacement(0 * state)
    trace.displacement(0.8 * state)
    trace.end_cycle(state, spherical=True)
    trace.displacement(1e8 * state)
    trace.end_cycle(state, spherical=True)
    assert trace.rows[0]["saturation"] == pytest.approx(0.5 / math.sqrt(2))
    assert trace.rows[1]["saturation"] == pytest.approx(1.0)


@pytest.mark.parametrize("update", ["clipped", "mobius"])
def test_saturation_includes_anchor_and_attention(update: CoreUpdate) -> None:
    cfg = ModelConfig(
        norm="post", core_update=update, width=8, heads=2, hidden=12, context=8, anchor_strength=1.6
    )
    model = LoopedTransformer(cfg).double()
    trace = CycleTrace()
    with torch.no_grad():
        for block in model.core:
            for parameter in block.parameters():
                parameter.zero_()
        model(torch.arange(8)[None, :], trace=trace)
    # Zero attention, then an MLP step consisting solely of the scaled anchor (length 0.8).
    for row in trace.rows:
        assert row["saturation"] == pytest.approx(0.5 / math.sqrt(2))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("window", [None, 2])
def test_trace_preserves_forward_and_backward(
    config: Config, window: int | None, device: str
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cfg = replace(config.model, anchor_strength=0.1)
    model = LoopedTransformer(cfg).to(device)
    reference = deepcopy(model)
    ids = torch.arange(16, device=device).reshape(2, 8)
    states: list[Tensor] = []

    def retain(module: nn.Module, inputs: tuple[Tensor, ...], state: Tensor) -> None:
        if state.requires_grad:
            state.retain_grad()
        states.append(state)

    with reference.core[-1].register_forward_hook(retain):
        expected = reference(ids, cycles=4, gradient_cycles=window)
    trace = CycleTrace()
    actual = model(ids, cycles=4, gradient_cycles=window, trace=trace)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.autograd.backward(expected.square().mean())
    torch.autograd.backward(actual.square().mean())
    for name, parameter in model.named_parameters():
        torch.testing.assert_close(
            parameter.grad, reference.get_parameter(name).grad, atol=0, rtol=0
        )
    assert len(trace.rows) == len(states) == 4
    for i, (row, state) in enumerate(zip(trace.rows, states, strict=True)):
        assert all(v is None or not v.requires_grad for v in row.values())
        assert (row["mean_norm_drift"] is None) == (cfg.norm == "pre")
        assert (row["saturation"] is None) == (cfg.core_update == "normalized")
        assert (row["two_cycle_distance"] is None) == (i == 0)
        if window and i < 4 - window:
            assert row["state_grad_norm"] is None
        else:
            assert state.grad is not None
            torch.testing.assert_close(row["state_grad_norm"], state.grad.norm())


def test_training_replay_and_preclip_norm(tmp_path: Path) -> None:
    cfg = Config(
        ModelConfig(norm="post", core_update="mobius", width=8, heads=2, hidden=12, context=8),
        TrainConfig(
            steps=3, accumulation=2, clip_norm=1e-5, min_cycles=2, max_cycles=7, gradient_cycles=2
        ),
    )
    checkpoint = tmp_path / "model.pt"
    path = tmp_path / "run" / "trace.jsonl"
    trainer = Trainer(cfg)
    trainer.train_step()
    trainer.save(checkpoint)
    expected = trainer.train_step()
    resumed = Trainer(cfg)
    resumed.resume(checkpoint)
    norms: list[float] = []

    original = nn.utils.clip_grad_norm_

    def clip(parameters: Iterable[Tensor], max_norm: float, *, error_if_nonfinite: bool) -> Tensor:
        grads = [p.grad.flatten() for p in resumed.model.parameters() if p.grad is not None]
        norms.append(float(torch.cat(grads).norm()))
        return original(parameters, max_norm, error_if_nonfinite=error_if_nonfinite)

    with diagnostic_log(path, cfg, checkpoint, "cpu", "train") as log:
        assert log is not None
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(nn.utils, "clip_grad_norm_", clip)
            assert resumed.train_step(diagnostics=log) == expected
    torch.testing.assert_close(
        trainer.model.state_dict(), resumed.model.state_dict(), atol=0, rtol=0
    )
    assert resumed.train_step() == trainer.train_step()
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(norms) == 1 and norms[0] > cfg.training.clip_norm
    assert {r["batch_index"] for r in rows} == {2, 3}
    for row in rows:
        assert row["step"] == 2 and row["split"] == "train"
        assert row["global_grad_norm"] == pytest.approx(norms[0])
        assert (row["state_grad_norm"] is None) == (row["cycle"] <= row["cycles"] - 2)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("task,unit", [("register", "commands"), ("bracket", "pairs")])
def test_cli_difficulty_and_timing(
    device: str, task: Task, unit: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    config = tmp_path / "tiny.toml"
    config.write_text(
        '[model]\nnorm="post"\ncore_update="clipped"\nwidth=8\nheads=2\nhidden=12\ncontext=257\n'
        f'[training]\ntask="{task}"\nsteps=1\naccumulation=1\n'
    )
    checkpoint = tmp_path / "run.pt"
    training = tmp_path / "train.jsonl"
    validation = tmp_path / "validate.jsonl"
    sweep = tmp_path / "sweep.jsonl"
    args = [
        "train",
        "--device",
        device,
        "--config",
        str(config),
        "--checkpoint",
        str(checkpoint),
        "--diagnostics-jsonl",
    ]
    monkeypatch.setattr("sys.argv", [*args, str(checkpoint)])
    with pytest.raises(SystemExit, match="diagnostics-jsonl"):
        train.main()
    monkeypatch.setattr("sys.argv", [*args, str(training)])
    train.main()
    rows = [json.loads(line) for line in training.read_text().splitlines()]
    assert len(rows) == 3
    assert all(8 <= r[unit] <= 32 and r["input_length"] == 2 * r[unit] + 1 for r in rows)

    calls: list[tuple[int, bool]] = []
    forward = LoopedTransformer.forward

    def observe(
        self: LoopedTransformer, ids: Tensor, *, cycles: int, trace: CycleTrace | None = None
    ) -> Tensor:
        calls.append((cycles, trace is not None))
        return forward(self, ids, cycles=cycles, trace=trace)

    monkeypatch.setattr(LoopedTransformer, "forward", observe)
    args = [
        "evaluate",
        "--device",
        device,
        "--checkpoint",
        str(checkpoint),
        "--batches",
        "1",
        f"--{unit}",
        "64",
    ]
    profile = [*args, "--sweep", "3", "1", "--warmup", "1", "--jsonl", str(sweep)]
    monkeypatch.setattr("sys.argv", [*profile, "--diagnostics-jsonl", str(sweep)])
    with pytest.raises(SystemExit):
        evaluate.main()
    monkeypatch.setattr("sys.argv", [*profile, "--diagnostics-jsonl", str(validation)])
    evaluate.main()
    assert calls == [(3, False), (3, False), (1, False), (1, False), (3, True)]
    assert len(sweep.read_text().splitlines()) == 2
    rows = [json.loads(line) for line in validation.read_text().splitlines()]
    assert [r["cycle"] for r in rows] == [1, 2, 3]
    for row in rows:
        assert row["step"] == 1 and row["split"] == "validation" and row[unit] == 64
        assert row["config"]["model"]["core_update"] == "clipped"
        assert 0 < row["saturation"] <= 1
        assert row["global_grad_norm"] is row["state_grad_norm"] is None

    single = tmp_path / "single.jsonl"
    monkeypatch.setattr("sys.argv", [*args, "--cycles", "3", "--diagnostics-jsonl", str(single)])
    evaluate.main()
    assert single.read_text() == validation.read_text()
    with pytest.raises(SystemExit, match="diagnostics-jsonl"):
        evaluate.main()


def test_undefined_alignment(tmp_path: Path) -> None:
    trace = CycleTrace()
    state = torch.tensor([[[1.0, 0.0]]])
    trace.start(state)
    trace.end_cycle(torch.zeros_like(state), spherical=True)
    path = tmp_path / "zero.jsonl"
    cfg = Config(ModelConfig(norm="post"), TrainConfig())
    with diagnostic_log(path, cfg, tmp_path / "model.pt", "cpu", "validation") as log:
        assert log is not None
        log.write(trace, step=0, index=0)
    row = json.loads(path.read_text())
    assert row["angular_step"] is row["anchor_alignment"] is None
    assert row["max_norm_drift"] == 1
