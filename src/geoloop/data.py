"""Deterministic synthetic bytes indexed by split and microbatch."""

from hashlib import sha256
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from .config import REGISTER_LENGTHS, REGISTER_TRAIN_RANGE, Config


def copy_batch(
    config: Config, split: Literal["train", "validation"], index: int, device: torch.device
) -> tuple[Tensor, Tensor]:
    """Repeat a random prefix at a fixed delay, then shift by one byte.

    Each split and microbatch has its own reproducible stream. The next index
    is the entire sampler state, independent of process RNGs or evaluation.
    """
    if index < 0 or split not in ("train", "validation"):
        raise ValueError("expected a known split and a nonnegative batch index")
    settings = config.training
    seed = np.random.SeedSequence([settings.seed, int(split == "validation"), index])
    rng = np.random.default_rng(seed)
    prefix = rng.integers(256, size=(settings.batch_size, settings.delay), dtype=np.int64)
    offsets = np.arange(config.model.context + 1) % settings.delay
    sequence = torch.from_numpy(prefix[:, offsets].copy()).to(device)
    return sequence[:, :-1], sequence[:, 1:]


def register_batch(
    config: Config,
    split: Literal["train", "validation"],
    index: int,
    device: torch.device,
    *,
    commands: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Return [B, 2*N+1] write/query prompts and [B] last-write answers.

    A write is an address byte (16..19) followed by a value (0..15).
    The final byte (32..35) queries one register, with no answer in the input.
    """
    if index < 0 or split not in ("train", "validation"):
        raise ValueError("expected a known split and a nonnegative batch index")
    settings = config.training
    validation = split == "validation"
    if validation:
        if type(commands) is not int or commands not in REGISTER_LENGTHS:
            raise ValueError(f"validation commands must be one of {REGISTER_LENGTHS}")
    else:
        if commands is not None:
            raise ValueError("training command count is sampled per microbatch")
        lengths = np.random.default_rng([settings.seed, 3, index])
        commands = int(lengths.integers(*REGISTER_TRAIN_RANGE, endpoint=True))

    rng = np.random.default_rng([settings.seed, 4, int(validation), index, commands])
    prompts = np.empty((settings.batch_size, 2 * commands + 1), dtype=np.uint8)
    answers = np.empty(settings.batch_size, dtype=np.int64)
    for row, prompt in enumerate(prompts):
        writes = prompt[:-1]
        query = int(rng.integers(4))
        prompt[-1] = 32 + query
        while True:
            # Initialize all four registers in shuffled order, then overwrite them.
            addresses, values = writes[::2], writes[1::2]
            addresses[:4] = 16 + rng.permutation(4)
            addresses[4:] = rng.integers(16, 20, size=commands - 4)
            hits = np.flatnonzero(addresses == 16 + query)
            if len(hits) < 2:
                continue
            values[:] = rng.integers(16, size=commands)
            if values[hits[-1]] == values[hits[-2]]:
                continue
            # Partition the write history itself, independent of seed and query.
            if (sha256(writes).digest()[0] < 128) == validation:
                answers[row] = values[hits[-1]]
                break
    inputs = torch.from_numpy(prompts).to(device=device, dtype=torch.long)
    return inputs, torch.from_numpy(answers).to(device)


def task_batch(
    config: Config,
    split: Literal["train", "validation"],
    index: int,
    device: torch.device,
    *,
    commands: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Select the checkpoint's task without changing the original delayed-copy stream."""
    if config.training.task == "register":
        return register_batch(config, split, index, device, commands=commands)
    if commands is not None:
        raise ValueError("commands applies only to register tracking")
    return copy_batch(config, split, index, device)


def scored_logits(logits: Tensor, targets: Tensor) -> Tensor:
    """Select the final query for one-answer prompts, or all positions for byte sequences."""
    if targets.ndim == 1:
        return logits[:, -1, :]
    return logits.flatten(0, 1)
