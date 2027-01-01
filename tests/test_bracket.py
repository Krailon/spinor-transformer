"""Maximum nesting depth is one answer per balanced parenthesis string."""

import json
import math
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from geoloop import evaluate
from geoloop.config import Config
from geoloop.data import bracket_batch, task_batch
from geoloop.train import Trainer

CPU = torch.device("cpu")
LENGTHS = (8, 16, 32, 64, 128)


@pytest.fixture
def bracket_config(config: Config) -> Config:
    return Config(
        replace(config.model, context=257, anchor_strength=0.1),
        replace(config.training, task="bracket", min_cycles=2, max_cycles=7, gradient_cycles=2),
    )


def test_bracket_settings() -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    for norm in ("pre", "post"):
        base = Config.load(root / f"phase1_random_anchor_truncated_copy_{norm}.toml")
        bracket = Config.load(root / f"phase1_random_anchor_truncated_bracket_{norm}.toml")
        assert bracket == replace(base, training=replace(base.training, task="bracket"))
    with pytest.raises(ValueError, match="context"):
        replace(bracket, model=replace(bracket.model, context=256))
    with pytest.raises(ValueError, match="pairs"):
        task_batch(base, "validation", 0, CPU, pairs=8)
    with pytest.raises(ValueError, match="commands"):
        task_batch(bracket, "validation", 0, CPU, commands=8)
    with pytest.raises(ValueError, match="pairs"):
        bracket_batch(bracket, "validation", 0, CPU, pairs=12)
    with pytest.raises(ValueError, match="sampled"):
        bracket_batch(bracket, "train", 0, CPU, pairs=64)


def check_prompts(inputs: Tensor, answers: Tensor, *, validation: bool) -> None:
    assert inputs.dtype == answers.dtype == torch.long
    assert answers.shape == (inputs.size(0),)
    for prompt, answer in zip(inputs.tolist(), answers.tolist(), strict=True):
        word = bytes(prompt[:-1])
        assert prompt[-1] == ord("?")
        assert (sha256(word).digest()[0] < 128) == validation
        # Parse the prompt independently of the sampler.
        stack = []
        peak = 0
        for token in word:
            if token == ord("("):
                stack.append(token)
                peak = max(peak, len(stack))
            else:
                assert token == ord(")") and stack
                stack.pop()
        assert not stack and 2 <= peak == answer <= 6


def test_lengths_peaks_and_replay(bracket_config: Config) -> None:
    lengths = set()
    original = task_batch(bracket_config, "train", 0, CPU)
    for index in range(256):
        inputs, answers = task_batch(bracket_config, "train", index, CPU)
        check_prompts(inputs, answers, validation=False)
        lengths.add(inputs.size(1))
    assert lengths == {2 * n + 1 for n in range(8, 33)}

    for pairs in LENGTHS:
        labels: list[int] = []
        for index in range(5):
            inputs, answers = task_batch(bracket_config, "validation", index, CPU, pairs=pairs)
            assert inputs.shape == (2, 2 * pairs + 1)
            check_prompts(inputs, answers, validation=True)
            labels.extend(answers.tolist())
            torch.testing.assert_close(
                (inputs, answers),
                bracket_batch(bracket_config, "validation", index, CPU, pairs=pairs),
            )
        assert sorted(labels[:5]) == sorted(labels[5:]) == [2, 3, 4, 5, 6]
    torch.testing.assert_close(original, bracket_batch(bracket_config, "train", 0, CPU))


def test_query_loss_and_resume(bracket_config: Config, tmp_path: Path) -> None:
    trainer = Trainer(bracket_config)
    outputs: list[Tensor] = []

    def capture(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        output.retain_grad()
        outputs.append(output)

    with trainer.model.register_forward_hook(capture):
        loss = trainer.train_step()
    expected = []
    for index, logits in enumerate(outputs):
        _, answers = bracket_batch(bracket_config, "train", index, CPU)
        expected.append(F.cross_entropy(logits[:, -1].detach(), answers).item())
        assert logits.grad is not None
        assert logits.grad[:, :-1].count_nonzero() == 0
        assert (logits.grad[:, -1].abs().sum(-1) > 0).all()
    assert loss == pytest.approx(sum(expected) / bracket_config.training.accumulation)

    checkpoint = tmp_path / "bracket.pt"
    trainer.save(checkpoint)
    resumed = Trainer(bracket_config)
    resumed.resume(checkpoint)
    assert trainer.train_step() == resumed.train_step()
    torch.testing.assert_close(
        trainer.model.state_dict(), resumed.model.state_dict(), rtol=0, atol=0
    )


def test_bracket_scoring_and_sweep(bracket_config: Config) -> None:
    model = Trainer(bracket_config).model

    def predict_three(module: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        output.zero_()
        output[:, -1, 3] = 1

    with model.register_forward_hook(predict_three):
        result = evaluate.evaluate(model, bracket_config, 5)
        assert result.pairs == 32 and result.commands is None
        rows = evaluate.evaluate_sweep(model, bracket_config, 5, depths=[1, 2], warmup=0)
    assert [(row.pairs, row.cycles) for row in rows] == [
        (n, depth) for n in LENGTHS for depth in (1, 2)
    ]
    for row in [result, *rows]:
        assert row.targets == 10 and row.correct == 2
        assert row.mean_loss == pytest.approx(math.log(255 + math.e) - 0.2)


def test_bracket_cli(
    bracket_config: Config,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    checkpoint = tmp_path / "bracket.pt"
    Trainer(bracket_config).save(checkpoint)
    args = ["evaluate", "--checkpoint", str(checkpoint)]
    monkeypatch.setattr("sys.argv", args)
    evaluate.main()
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines] == [f"pairs={n}" for n in LENGTHS]
    assert all("exact_match=" in line and "nats_per_answer=" in line for line in lines)
    output = tmp_path / "sweep.jsonl"
    monkeypatch.setattr(
        "sys.argv",
        [*args, "--pairs", "64", "--sweep", "1", "--batches", "1", "--jsonl", str(output)],
    )
    evaluate.main()
    row = json.loads(output.read_text())
    assert row["pairs"] == 64 and row["cycles"] == 1 and row["targets"] == 2
    assert row["exact_match"] == row["correct"] / 2
    assert row["nats_per_answer"] == row["nats"] / 2
    assert row["answers_per_second"] == pytest.approx(2 / row["forward_seconds"])


@pytest.mark.gpu
def test_bracket_cuda(bracket_config: Config) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    trainer = Trainer(bracket_config, "cuda")
    assert math.isfinite(trainer.train_step())
    rows = evaluate.evaluate_sweep(trainer.model, bracket_config, 1, depths=[1, 4], warmup=1)
    assert len(rows) == 10
    for row in rows:
        assert row.targets == 2 and 0 <= row.accuracy <= 1
        assert math.isfinite(row.mean_loss) and row.peak_cuda_bytes
