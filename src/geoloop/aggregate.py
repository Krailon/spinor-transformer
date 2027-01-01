"""Paired Phase 2 summaries at fixed task, difficulty and inference depth."""

import json
import math
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev
from typing import Any

from .config import BRACKET_LENGTHS, REGISTER_LENGTHS, Config, CoreUpdate
from .evaluate import DEFAULT_DEPTHS, DEFAULT_WARMUP

UPDATES: tuple[CoreUpdate, ...] = ("normalized", "clipped", "mobius")
Row = dict[str, Any]


def read_sweep(path: Path, config: Config, device: str, batches: int) -> list[Row]:
    """Reject partial, duplicated or mismatched sweeps before accepting a job."""
    settings = config.training
    difficulties: list[tuple[int | None, int | None]] = [(None, None)]
    if settings.task == "register":
        difficulties = [(n, None) for n in REGISTER_LENGTHS]
    elif settings.task == "bracket":
        difficulties = [(None, n) for n in BRACKET_LENGTHS]
    expected = {(n, p, depth) for n, p in difficulties for depth in DEFAULT_DEPTHS}
    targets = batches * settings.batch_size
    if settings.task == "copy":
        targets *= config.model.context
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    for row in rows:
        key = (row.get("commands"), row.get("pairs"), row["cycles"])
        if (
            key not in expected
            or row["config"] != asdict(config)
            or row["step"] != settings.steps
            or row["device"] != device
            or row["batches"] != batches
            or row["warmup"] != DEFAULT_WARMUP
            or row["targets"] != targets
        ):
            raise ValueError(f"unexpected sweep record {key} in {path}")
        expected.remove(key)
    if expected:
        raise ValueError(f"incomplete sweep in {path}")
    return rows


def _stats(values: dict[int, float]) -> Row:
    samples = list(values.values())
    return {
        "by_seed": {str(k): v for k, v in values.items()},
        "mean": mean(samples),
        "standard_error": stdev(samples) / math.sqrt(len(samples)) if len(samples) > 1 else None,
    }


def paired_metrics(
    task: str,
    group: dict[tuple[str, int], Row],
    seeds: Sequence[int],
    *,
    include_depth: bool = False,
) -> Row:
    """Compute differences after pairing measurements by seed, including at unequal depths."""
    if set(group) != {(arm, seed) for arm in UPDATES for seed in seeds}:
        raise ValueError(f"incomplete seed pairing for {task}")
    metrics = (
        ["bits_per_byte", "accuracy", "bytes_per_second"]
        if task == "copy"
        else ["exact_match", "nats_per_answer", "answers_per_second"]
    )
    metrics.extend(["forward_seconds", "block_evaluations", "p50_ms", "p95_ms"])
    if any(row["peak_cuda_bytes"] is not None for row in group.values()):
        metrics.append("peak_cuda_bytes")
    if include_depth:
        metrics.append("cycles")
    estimates = {}
    for metric in metrics:
        samples = {arm: {seed: group[arm, seed][metric] for seed in seeds} for arm in UPDATES}
        arms = {arm: _stats(values) for arm, values in samples.items()}
        differences = {}
        for i, left in enumerate(UPDATES):
            for right in UPDATES[:i]:
                paired = {s: samples[left][s] - samples[right][s] for s in seeds}
                differences[f"{left}_minus_{right}"] = _stats(paired)
        estimates[metric] = {"arms": arms, "paired_differences": differences}
    return estimates


def summarize(rows: Sequence[Row], seeds: Sequence[int]) -> list[Row]:
    """Pair by seed before reducing. Differences have the units and sign of left minus right."""
    groups: dict[tuple[str, int | None, int | None, int], dict[tuple[str, int], Row]] = defaultdict(
        dict
    )
    for row in rows:
        cfg = row["config"]
        group = groups[
            cfg["training"]["task"], row.get("commands"), row.get("pairs"), row["cycles"]
        ]
        key = (cfg["model"]["core_update"], cfg["training"]["seed"])
        if key in group:
            raise ValueError(f"duplicate result for {key}")
        group[key] = row

    result = []
    for (task, commands, pairs, cycles), group in groups.items():
        result.append(
            {
                "task": task,
                "commands": commands,
                "pairs": pairs,
                "cycles": cycles,
                "n_seeds": len(seeds),
                "metrics": paired_metrics(task, group, seeds),
            }
        )
    return result
