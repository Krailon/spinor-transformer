"""Score deterministic validation bytes at one depth or sweep full-sequence inference depths."""

import argparse
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import perf_counter_ns

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

from .checkpoint import load_checkpoint, revision
from .config import (
    BRACKET_LENGTHS,
    BRACKET_TRAIN_RANGE,
    REGISTER_LENGTHS,
    REGISTER_TRAIN_RANGE,
    Config,
)
from .data import scored_logits, task_batch
from .diagnostics import CycleTrace, DiagnosticLog, diagnostic_log
from .model import LoopedTransformer

DEFAULT_DEPTHS = (1, 2, 3, 4, 6, 8, 12, 16)
DEFAULT_BATCHES = 20
DEFAULT_WARMUP = 2


@dataclass(frozen=True)
class Metrics:
    nats: float
    targets: int
    correct: int
    commands: int | None = field(default=None, kw_only=True)
    pairs: int | None = field(default=None, kw_only=True)

    @property
    def answer_only(self) -> bool:
        return self.commands is not None or self.pairs is not None

    @property
    def accuracy(self) -> float:
        """Top-1 accuracy per scored byte, equal to exact match for single-byte answers."""
        return self.correct / self.targets

    @property
    def mean_loss(self) -> float:
        return self.nats / self.targets

    @property
    def bits_per_byte(self) -> float:
        return self.nats / (self.targets * math.log(2))


@dataclass(frozen=True)
class DepthMetrics(Metrics):
    """Quality and forward-only cost for one depth, excluding warmup."""

    cycles: int
    block_evaluations: int
    forward_seconds: float
    p50_ms: float
    p95_ms: float
    peak_cuda_bytes: int | None

    @property
    def bytes_per_second(self) -> float:
        return self.targets / self.forward_seconds


def _timed_forward(
    model: LoopedTransformer, inputs: Tensor, cycles: int
) -> tuple[Tensor, int, int | None]:
    """Time one resident batch. Exclude data generation, transfer and scoring."""
    device = inputs.device
    if inputs.is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter_ns()
    logits = model(inputs, cycles=cycles)
    if inputs.is_cuda:
        torch.cuda.synchronize(device)
    elapsed = perf_counter_ns() - start
    peak = torch.cuda.max_memory_allocated(device) if inputs.is_cuda else None
    return logits, elapsed, peak


@torch.inference_mode()
def _score(
    model: LoopedTransformer,
    config: Config,
    batches: int,
    cycles: int,
    *,
    warmup: int | None,
    commands: int | None,
    pairs: int | None,
) -> Metrics:
    """Use the same ordered validation prefix at every depth. None disables profiling."""
    if type(batches) is not int or batches < 1:
        raise ValueError("batches must be positive")
    if model.config != config.model:
        raise ValueError("evaluation model configuration mismatch")
    device = next(model.parameters()).device
    modes = {module: module.training for module in model.modules()}
    model.eval()
    nats = 0.0
    count = correct = 0
    durations: list[int] = []
    peak = None
    try:
        if warmup:
            inputs = task_batch(config, "validation", 0, device, commands=commands, pairs=pairs)[0]
            for _ in range(warmup):
                model(inputs, cycles=cycles)
            del inputs
        for index in range(batches):
            inputs, targets = task_batch(
                config, "validation", index, device, commands=commands, pairs=pairs
            )
            if warmup is None:
                logits = model(inputs, cycles=cycles)
            else:
                logits, elapsed, allocated = _timed_forward(model, inputs, cycles)
                durations.append(elapsed)
                if allocated is not None:
                    peak = max(peak or 0, allocated)
            logits = scored_logits(logits, targets)
            targets = targets.reshape(-1)
            correct += int((logits.argmax(dim=-1) == targets).sum().item())
            nats += F.cross_entropy(logits, targets, reduction="sum").item()
            count += targets.numel()
            del logits
    finally:
        for module, mode in modes.items():
            module.training = mode
    if warmup is None:
        return Metrics(nats, count, correct, commands=commands, pairs=pairs)
    p50, p95 = np.percentile(durations, [50, 95]) / 1e6
    return DepthMetrics(
        nats=nats,
        targets=count,
        correct=correct,
        commands=commands,
        pairs=pairs,
        cycles=cycles,
        block_evaluations=batches * (2 + config.model.core_blocks * cycles),
        forward_seconds=sum(durations) / 1e9,
        p50_ms=float(p50),
        p95_ms=float(p95),
        peak_cuda_bytes=peak,
    )


def evaluate(
    model: LoopedTransformer,
    config: Config,
    batches: int,
    *,
    cycles: int | None = None,
    commands: int | None = None,
    pairs: int | None = None,
) -> Metrics:
    """Score one depth and difficulty, defaulting to the longest training length."""
    depth = config.model.cycles if cycles is None else cycles
    if config.training.task == "register" and commands is None:
        commands = REGISTER_TRAIN_RANGE[1]
    if config.training.task == "bracket" and pairs is None:
        pairs = BRACKET_TRAIN_RANGE[1]
    return _score(model, config, batches, depth, warmup=None, commands=commands, pairs=pairs)


def _difficulties(
    config: Config, commands: int | None, pairs: int | None
) -> tuple[tuple[int | None, int | None], ...]:
    if config.training.task == "register" and commands is None:
        return tuple((n, pairs) for n in REGISTER_LENGTHS)
    if config.training.task == "bracket" and pairs is None:
        return tuple((commands, n) for n in BRACKET_LENGTHS)
    return ((commands, pairs),)


def _validate_sweep(depths: Sequence[int], warmup: int) -> None:
    if not depths or any(type(d) is not int or d < 1 for d in depths):
        raise ValueError("depths must be a nonempty sequence of positive integers")
    if len(set(depths)) != len(depths):
        raise ValueError("depths must be distinct")
    if type(warmup) is not int or warmup < 0:
        raise ValueError("warmup must be a nonnegative integer")


def evaluate_sweep(
    model: LoopedTransformer,
    config: Config,
    batches: int = DEFAULT_BATCHES,
    *,
    depths: Sequence[int] = DEFAULT_DEPTHS,
    warmup: int = DEFAULT_WARMUP,
    commands: int | None = None,
    pairs: int | None = None,
) -> list[DepthMetrics]:
    """Measure each difficulty at every requested depth in order."""
    _validate_sweep(depths, warmup)
    results = []
    for writes, count in _difficulties(config, commands, pairs):
        for depth in depths:
            metrics = _score(
                model, config, batches, depth, warmup=warmup, commands=writes, pairs=count
            )
            assert isinstance(metrics, DepthMetrics)
            results.append(metrics)
    return results


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    difficulty = parser.add_mutually_exclusive_group()
    difficulty.add_argument(
        "--commands",
        type=int,
        choices=REGISTER_LENGTHS,
        help="Restrict register tracking to one command count (default all)",
    )
    difficulty.add_argument(
        "--pairs",
        type=int,
        choices=BRACKET_LENGTHS,
        help="Restrict bracket depth to one pair count (default all)",
    )
    parser.add_argument(
        "--batches", type=int, help=f"Scored batches (default 1, or {DEFAULT_BATCHES} for sweeps)"
    )
    depth = parser.add_mutually_exclusive_group()
    depth.add_argument("--cycles", type=int, help="Override the checkpoint's model.cycles")
    depth.add_argument(
        "--sweep",
        type=int,
        nargs="*",
        metavar="N",
        help=f"Profile these depths (default {DEFAULT_DEPTHS})",
    )
    parser.add_argument(
        "--warmup", type=int, help=f"Unscored forwards per sweep depth (default {DEFAULT_WARMUP})"
    )
    parser.add_argument("--jsonl", type=Path, help="Write sweep records to a new JSON Lines file")
    parser.add_argument(
        "--diagnostics-jsonl", type=Path, help="New file for untimed cycle diagnostics"
    )
    args = parser.parse_args()
    if args.cycles is not None and args.cycles < 1:
        parser.error("--cycles must be positive")
    if args.batches is not None and args.batches < 1:
        parser.error("--batches must be positive")
    if args.sweep is None and (args.jsonl is not None or args.warmup is not None):
        parser.error("--jsonl and --warmup require --sweep")
    if args.sweep is not None:
        args.sweep = args.sweep or DEFAULT_DEPTHS
        args.warmup = DEFAULT_WARMUP if args.warmup is None else args.warmup
        try:
            _validate_sweep(args.sweep, args.warmup)
        except ValueError as exc:
            parser.error(str(exc))
    if args.jsonl and args.jsonl.exists():
        parser.error("choose a new --jsonl path")
    if (
        args.jsonl
        and args.diagnostics_jsonl
        and args.jsonl.resolve() == args.diagnostics_jsonl.resolve()
    ):
        parser.error("--jsonl and --diagnostics-jsonl require distinct files")
    return args


def _quality(metrics: Metrics) -> str:
    if metrics.answer_only:
        length = (
            f"pairs={metrics.pairs}"
            if metrics.pairs is not None
            else f"commands={metrics.commands}"
        )
        return (
            f"{length} answers={metrics.targets} "
            f"exact_match={metrics.accuracy:.6f} nats_per_answer={metrics.mean_loss:.6f}"
        )
    return f"targets={metrics.targets} bits_per_byte={metrics.bits_per_byte:.6f}"


def main() -> None:
    args = _parse_args()
    state = load_checkpoint(args.checkpoint)
    config = Config.from_dict(state["config"])
    if args.commands is not None and config.training.task != "register":
        raise SystemExit("--commands requires a register tracking checkpoint")
    if args.pairs is not None and config.training.task != "bracket":
        raise SystemExit("--pairs requires a bracket depth checkpoint")
    model = LoopedTransformer(config.model)
    model.load_state_dict(state["model"])
    model.to(args.device)
    with diagnostic_log(
        args.diagnostics_jsonl,
        config,
        args.checkpoint,
        args.device,
        "validation",
        state.get("commit"),
    ) as log:
        _report(args, model, config, state["step"], state.get("commit"))
        if log is not None:
            _trace_validation(args, model, config, state["step"], log)


@torch.inference_mode()
def _trace_validation(
    args: argparse.Namespace,
    model: LoopedTransformer,
    config: Config,
    step: int,
    log: DiagnosticLog,
) -> None:
    """Replay only after scoring and timing. Shorter depths share the same core prefix."""
    model.eval()
    cycles = max(args.sweep) if args.sweep else args.cycles or config.model.cycles
    batches = args.batches or (DEFAULT_BATCHES if args.sweep else 1)
    device = torch.device(args.device)
    for commands, pairs in _difficulties(config, args.commands, args.pairs):
        for index in range(batches):
            inputs, _ = task_batch(
                config, "validation", index, device, commands=commands, pairs=pairs
            )
            trace = CycleTrace()
            model(inputs, cycles=cycles, trace=trace)
            log.write(trace, step=step, index=index)


def _report(
    args: argparse.Namespace,
    model: LoopedTransformer,
    config: Config,
    step: int,
    checkpoint_commit: str | None,
) -> None:
    if args.sweep is None:
        cycles = config.model.cycles if args.cycles is None else args.cycles
        for commands, pairs in _difficulties(config, args.commands, args.pairs):
            metrics = evaluate(
                model, config, args.batches or 1, cycles=cycles, commands=commands, pairs=pairs
            )
            print(f"{_quality(metrics)} cycles={cycles}")
        return

    batches = args.batches or DEFAULT_BATCHES
    results = evaluate_sweep(
        model,
        config,
        batches,
        depths=args.sweep,
        warmup=args.warmup,
        commands=args.commands,
        pairs=args.pairs,
    )
    for row in results:
        rate = "answers_per_second" if row.answer_only else "bytes_per_second"
        accuracy = "" if row.answer_only else f"accuracy={row.accuracy:.6f} "
        print(
            f"cycles={row.cycles} {_quality(row)} {accuracy}"
            f"block_evaluations={row.block_evaluations} "
            f"{rate}={row.bytes_per_second:.2f} p50_ms={row.p50_ms:.3f} "
            f"p95_ms={row.p95_ms:.3f} peak_cuda_bytes={row.peak_cuda_bytes}"
        )
    if args.jsonl:
        metadata = {
            "checkpoint": str(args.checkpoint),
            "checkpoint_commit": checkpoint_commit,
            "evaluation_commit": revision(),
            "step": step,
            "config": asdict(config),
            "device": args.device,
            "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
            "cuda_build": torch.version.cuda,
            "dtype": str(next(model.parameters()).dtype),
            "torch_version": torch.__version__,
            "threads": torch.get_num_threads(),
            "batches": batches,
            "warmup": args.warmup,
        }
        args.jsonl.parent.mkdir(parents=True, exist_ok=True)
        with args.jsonl.open("x", encoding="utf-8") as output:
            for row in results:
                record = {
                    **metadata,
                    **asdict(row),
                    "bits_per_byte": row.bits_per_byte,
                    "accuracy": row.accuracy,
                    "bytes_per_second": row.bytes_per_second,
                }
                if row.pairs is None:
                    del record["pairs"]
                if row.answer_only:
                    record.update(
                        exact_match=row.accuracy,
                        nats_per_answer=row.mean_loss,
                        answers_per_second=row.bytes_per_second,
                    )
                print(json.dumps(record, allow_nan=False), file=output)


if __name__ == "__main__":
    main()
