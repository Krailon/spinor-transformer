"""The real pilot is only dry-run. Execution uses temporary two-step configurations."""

import json
import math
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from geoloop import evaluate, experiment, train
from geoloop.aggregate import UPDATES, Row, read_sweep, summarize
from geoloop.checkpoint import load_checkpoint
from geoloop.config import Config
from geoloop.evaluate import DEFAULT_DEPTHS
from geoloop.matched_cost import analyze, policy


def test_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "pilot"
    monkeypatch.setattr(sys, "argv", ["experiment", "--dry-run", "--output", str(output)])
    with patch.object(experiment, "_worker") as worker:
        experiment.main()
        worker.assert_not_called()
    lines = capsys.readouterr().out.splitlines()
    assert lines[1:] == [
        f"{task}-{arm}-{seed}"
        for task in ("copy", "register", "bracket")
        for seed in (17, 42, 73)
        for arm in UPDATES
    ]
    assert not output.exists()
    with pytest.raises(ValueError, match="distinct"):
        experiment.matrix(["copy"], [17, 17])
    with pytest.raises(ValueError, match="seed"):
        experiment.matrix(["copy"], [-1])


@pytest.fixture
def tiny(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    monkeypatch.setattr(experiment, "CONFIGS", tmp_path)
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    monkeypatch.setenv("MKL_NUM_THREADS", "1")
    for update in UPDATES:
        (tmp_path / f"phase2_copy_{update}.toml").write_text(
            f'[model]\nnorm="post"\ncore_update="{update}"\nwidth=8\nheads=2\ncontext=8\n'
            "hidden=12\ncore_blocks=1\nanchor_strength=0.1\n[training]\nsteps=2\n"
            "accumulation=1\nbatch_size=1\nmin_cycles=2\nmax_cycles=4\ngradient_cycles=2\n"
        )
    return [
        "experiment",
        "--output",
        str(tmp_path / "pilot"),
        "--tasks",
        "copy",
        "--seeds",
        "42",
        "--batches",
        "1",
        "--save-every",
        "1",
    ]


def test_unmatched_arms(tiny: list[str], tmp_path: Path) -> None:
    path = tmp_path / "phase2_copy_mobius.toml"
    path.write_text(path.read_text().replace("steps=2", "steps=3"))
    with pytest.raises(ValueError, match="unmatched"):
        experiment.matrix(["copy"], [42])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_subprocess_pilot(
    tiny: list[str], tmp_path: Path, device: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    output = tmp_path / "pilot"
    endpoint = ["--primary-task", "copy", "--primary-budget-ms", "10", "--min-gain", "0.01"]
    command = [*tiny, "--device", device, *endpoint]
    monkeypatch.setattr(sys, "argv", command)
    experiment.main()
    manifest = json.loads((output / "manifest.json").read_text())
    assert len(manifest["protocol"]["jobs"]) == 3
    assert "uv.lock" in manifest["protocol"]["hashes"]
    assert manifest["protocol"]["environment"]["device"] == device
    matched = (output / "matched_cost.json").read_bytes()
    chart = (output / "curves/copy.svg").read_bytes()
    report = json.loads(matched)
    assert report["policy"] == manifest["protocol"]["matched_cost"]
    assert report["verdict"] is not None
    summary = (output / "summary.json").read_text()
    groups = json.loads(summary)
    assert [g["cycles"] for g in groups] == list(DEFAULT_DEPTHS)
    for group in groups:
        assert ("peak_cuda_bytes" in group["metrics"]) == (device == "cuda")
        for arm in UPDATES:
            stats = group["metrics"]["bits_per_byte"]["arms"][arm]
            assert stats["mean"] == stats["by_seed"]["42"] and stats["standard_error"] is None
    for name in manifest["protocol"]["jobs"]:
        directory = output / name
        config = Config.load(directory / "config.toml")
        assert config.training.seed == 42
        assert load_checkpoint(directory / "last.pt")["step"] == 2
        done = json.loads((directory / "complete.json").read_text())
        validation = (directory / done["validation"]).read_text().splitlines()
        assert len(validation) == max(DEFAULT_DEPTHS)
        assert done["training"][0]["last_step"] == 2

    with patch.object(experiment, "_worker") as worker:
        with pytest.raises(SystemExit):
            experiment.main()
        replay = ["experiment", "--output", str(output), "--analyze-only"]
        monkeypatch.setattr(sys, "argv", replay)
        experiment.main()
        assert (output / "matched_cost.json").read_bytes() == matched
        assert (output / "curves/copy.svg").read_bytes() == chart
        monkeypatch.setattr(sys, "argv", [*replay, "--budgets-ms", "1", "7"])
        experiment.main()
        extra = json.loads((output / "exploratory/matched_cost.json").read_text())
        assert extra["verdict"] is None and extra["policy"]["budgets_ms"] == [1, 7]
        assert (output / "matched_cost.json").read_bytes() == matched
        monkeypatch.setattr(sys, "argv", [*replay, *endpoint])
        with pytest.raises(SystemExit):
            experiment.main()
        monkeypatch.setattr(sys, "argv", [*command, "--resume", "--min-gain", "0.02"])
        with pytest.raises(SystemExit):
            experiment.main()
        monkeypatch.setattr(sys, "argv", [*command, "--resume"])
        experiment.main()
        assert (output / "summary.json").read_text() == summary
        monkeypatch.setattr(sys, "argv", [*command, "--resume", "--batches", "2"])
        with pytest.raises(SystemExit):
            experiment.main()
        monkeypatch.setattr(sys, "argv", [*command, "--resume"])
        (output / "copy-clipped-42/attempt-0001/sweep.jsonl").write_text("")
        with pytest.raises(SystemExit):
            experiment.main()
        monkeypatch.setattr(sys, "argv", replay)
        with pytest.raises(SystemExit):
            experiment.main()
        worker.assert_not_called()


def test_interrupted_training_and_failed_evaluation(
    tiny: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "pilot"
    first = output / "copy-normalized-42"
    second = output / "copy-clipped-42"
    calls: list[tuple[str, str]] = []

    def worker(command: list[str], log: Path) -> None:
        job = log.parent.parent
        calls.append((job.name, log.stem))
        with patch.object(sys, "argv", command[3:]):
            if log.stem == "train":
                train.main()
            elif job == second and log.parent.name == "attempt-0001":
                raise subprocess.CalledProcessError(1, command)
            else:
                evaluate.main()

    save = train.Trainer.save

    def interrupt(trainer: train.Trainer, path: Path) -> None:
        if trainer.step == 2:
            raise KeyboardInterrupt
        save(trainer, path)

    monkeypatch.setattr(experiment, "_worker", worker)
    monkeypatch.setattr(sys, "argv", tiny)
    with patch.object(train.Trainer, "save", interrupt), pytest.raises(KeyboardInterrupt):
        experiment.main()
    assert json.loads((output / "status.json").read_text())["status"] == "interrupted"
    assert load_checkpoint(first / "last.pt")["step"] == 1
    assert not second.exists()
    monkeypatch.setattr(sys, "argv", [*tiny, "--resume"])
    with pytest.raises(SystemExit):
        experiment.main()
    assert not (output / "summary.json").exists()
    assert not (output / "copy-mobius-42").exists()
    assert json.loads((second / "attempt-0001/status.json").read_text())["status"] == "failed"
    experiment.main()
    assert calls.count((first.name, "train")) == 2
    assert calls.count((first.name, "evaluate")) == 1
    assert calls.count((second.name, "train")) == 1
    assert calls.count((second.name, "evaluate")) == 2
    parts = json.loads((first / "complete.json").read_text())["training"]
    assert [(p["first_step"], p["last_step"]) for p in parts] == [(1, 1), (2, 2)]
    assert (second / "attempt-0001/status.json").exists()
    cfg = Config.load(first / "config.toml")
    uninterrupted = train.Trainer(cfg)
    for _ in range(2):
        uninterrupted.train_step()
    torch.testing.assert_close(
        load_checkpoint(first / "last.pt")["model"],
        uninterrupted.model.state_dict(),
        atol=0,
        rtol=0,
    )
    sweep = first / "attempt-0002/sweep.jsonl"
    sweep.write_text(sweep.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="incomplete"):
        read_sweep(sweep, cfg, "cpu", 1)


def test_paired_summary() -> None:
    rows: list[Row] = []
    seeds = [17, 42, 73]
    for length in (8, 128):
        for arm, values in zip(UPDATES, ([2, 4, 6], [1, 2, 3], [3, 4, 5]), strict=True):
            for seed, value in zip(seeds, values, strict=True):
                rows.append(
                    {
                        "config": {
                            "model": {"core_update": arm},
                            "training": {"task": "register", "seed": seed},
                        },
                        "commands": length,
                        "cycles": 2,
                        "exact_match": value / 10,
                        "nats_per_answer": value,
                        "answers_per_second": 50,
                        "forward_seconds": 1,
                        "block_evaluations": 6,
                        "p50_ms": length,
                        "p95_ms": length + 1,
                        "peak_cuda_bytes": None,
                    }
                )
    groups = summarize(rows[::-1], seeds)
    assert {g["commands"] for g in groups} == {8, 128}
    for group in groups:
        metrics = group["metrics"]
        assert metrics["p50_ms"]["arms"]["mobius"]["mean"] == group["commands"]
        values = metrics["nats_per_answer"]
        assert values["arms"]["normalized"]["standard_error"] == pytest.approx(2 / math.sqrt(3))
        diffs = values["paired_differences"]
        assert diffs["mobius_minus_normalized"]["by_seed"] == {"17": 1, "42": 0, "73": -1}
        assert diffs["mobius_minus_normalized"]["standard_error"] == pytest.approx(1 / math.sqrt(3))
        assert diffs["mobius_minus_clipped"]["standard_error"] == 0
        assert diffs["clipped_minus_normalized"]["mean"] == -2
    with pytest.raises(ValueError, match="pairing"):
        summarize(rows[:-1], seeds)
    with pytest.raises(ValueError, match="duplicate"):
        summarize(rows + rows, seeds)


def test_all_pilot_sweep_groups(tmp_path: Path) -> None:
    """Exercise the full matrix using fabricated metric rows and no model execution."""
    rows: list[Row] = []
    jobs = experiment.matrix(experiment.TASKS, experiment.SEEDS)
    for name, cfg in jobs.items():
        task = cfg.training.task
        lengths = [cfg.model.context] if task == "copy" else [8, 16, 32, 64, 128]
        sweep = tmp_path / f"{name}.jsonl"
        with sweep.open("w") as output:
            for length in lengths:
                for depth in DEFAULT_DEPTHS:
                    row = {
                        "config": asdict(cfg),
                        "cycles": depth,
                        "step": cfg.training.steps,
                        "device": "cpu",
                        "batches": 1,
                        "warmup": evaluate.DEFAULT_WARMUP,
                        "targets": cfg.training.batch_size * (length if task == "copy" else 1),
                        "commands": length if task == "register" else None,
                        "pairs": length if task == "bracket" else None,
                        "bits_per_byte": 8,
                        "accuracy": 0,
                        "bytes_per_second": 1,
                        "exact_match": 0,
                        "nats_per_answer": 5,
                        "answers_per_second": 1,
                        "block_evaluations": 2 + cfg.model.core_blocks * depth,
                        "forward_seconds": 1,
                        "p50_ms": 1,
                        "p95_ms": 1,
                        "peak_cuda_bytes": None,
                    }
                    print(json.dumps(row), file=output)
        rows.extend(read_sweep(sweep, cfg, "cpu", 1))
    assert len(rows) == 792
    report = analyze(rows, experiment.SEEDS, policy(experiment.TASKS))
    assert len(report["groups"]) == 11
    for series in report["groups"]:
        (point,) = series["points"]
        assert point["metrics"]["cycles"]["arms"]["mobius"]["mean"] == 16
    groups = summarize(rows, experiment.SEEDS)
    assert len(groups) == 88
    for group in groups:
        assert group["n_seeds"] == 3
        assert ("exact_match" in group["metrics"]) == (group["task"] != "copy")
        assert (group["commands"] is not None) == (group["task"] == "register")
        assert (group["pairs"] is not None) == (group["task"] == "bracket")
