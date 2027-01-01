"""Deterministic synthetic bytes indexed by split and microbatch."""

from functools import cache
from hashlib import sha256
from random import Random
from typing import Literal

import numpy as np
import torch
from torch import Tensor

from .config import (
    BRACKET_LENGTHS,
    BRACKET_TRAIN_RANGE,
    REGISTER_LENGTHS,
    REGISTER_TRAIN_RANGE,
    Config,
)

BRACKET_DEPTHS = (2, 3, 4, 5, 6)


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


@cache
def _completions(left: int, balance: int, peak: int, reached: bool) -> int:
    """Count balanced suffixes of exactly left bytes with the requested overall peak."""
    if balance < 0 or balance > peak or balance > left:
        return 0
    if left == 0:
        return int(reached)
    return _completions(left - 1, balance + 1, peak, reached or balance + 1 == peak) + _completions(
        left - 1, balance - 1, peak, reached
    )


def _parentheses(pairs: int, peak: int, rng: Random) -> bytes:
    """Draw a uniform rank, then decode it one bracket at a time, '(' before ')'."""
    rank = rng.randrange(_completions(2 * pairs, 0, peak, False))
    balance = 0
    reached = False
    word = bytearray()
    for left in reversed(range(2 * pairs)):
        opening = _completions(left, balance + 1, peak, reached or balance + 1 == peak)
        if rank < opening:
            word.append(ord("("))
            balance += 1
            reached |= balance == peak
        else:
            rank -= opening
            word.append(ord(")"))
            balance -= 1
    return bytes(word)


def bracket_batch(
    config: Config,
    split: Literal["train", "validation"],
    index: int,
    device: torch.device,
    *,
    pairs: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Return balanced ASCII parentheses followed by '?' and a separate peak-depth byte."""
    if index < 0 or split not in ("train", "validation"):
        raise ValueError("expected a known split and a nonnegative batch index")
    settings = config.training
    validation = split == "validation"
    if validation:
        if type(pairs) is not int or pairs not in BRACKET_LENGTHS:
            raise ValueError(f"validation pairs must be one of {BRACKET_LENGTHS}")
    else:
        if pairs is not None:
            raise ValueError("training pair count is sampled per microbatch")
        pairs = Random(f"bracket/length/{settings.seed}/{index}").randint(*BRACKET_TRAIN_RANGE)

    rng = Random(f"bracket/{split}/{settings.seed}/{index}/{pairs}")
    prompts = np.empty((settings.batch_size, 2 * pairs + 1), dtype=np.uint8)
    prompts[:, -1] = ord("?")
    answers = np.empty(settings.batch_size, dtype=np.int64)
    for row, prompt in enumerate(prompts):
        if validation:
            # Every five successive examples cover all peaks in the same order at each length.
            group, offset = divmod(index * settings.batch_size + row, len(BRACKET_DEPTHS))
            labels = Random(f"bracket/labels/{settings.seed}/{group}")
            peak = labels.sample(BRACKET_DEPTHS, len(BRACKET_DEPTHS))[offset]
        else:
            peak = rng.choice(BRACKET_DEPTHS)
        # Keep the chosen depth fixed while partitioning words across splits.
        while True:
            word = _parentheses(pairs, peak, rng)
            if (sha256(word).digest()[0] < 128) == validation:
                break
        prompt[:-1] = np.frombuffer(word, dtype=np.uint8)
        answers[row] = peak
    inputs = torch.from_numpy(prompts).to(device=device, dtype=torch.long)
    return inputs, torch.from_numpy(answers).to(device)


def task_batch(
    config: Config,
    split: Literal["train", "validation"],
    index: int,
    device: torch.device,
    *,
    commands: int | None = None,
    pairs: int | None = None,
) -> tuple[Tensor, Tensor]:
    """Select the checkpoint's task without changing the original delayed-copy stream."""
    if pairs is not None and config.training.task != "bracket":
        raise ValueError("pairs applies only to bracket depth")
    if config.training.task == "register":
        return register_batch(config, split, index, device, commands=commands)
    if commands is not None:
        raise ValueError("commands applies only to register tracking")
    if config.training.task == "bracket":
        return bracket_batch(config, split, index, device, pairs=pairs)
    return copy_batch(config, split, index, device)


def scored_logits(logits: Tensor, targets: Tensor) -> Tensor:
    """Select the final query for one-answer prompts, or all positions for byte sequences."""
    if targets.ndim == 1:
        return logits[:, -1, :]
    return logits.flatten(0, 1)
