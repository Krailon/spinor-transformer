"""Deterministic synthetic bytes indexed by split and microbatch."""

from typing import Literal

import numpy as np
import torch
from torch import Tensor

from .config import Config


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
