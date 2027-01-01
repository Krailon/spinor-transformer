"""Training depth is a property of a microbatch, independent of its bytes."""

import numpy as np

from .config import Config


def training_cycles(config: Config, index: int) -> int:
    """Select a single depth for the zero-based global training microbatch."""
    if index < 0:
        raise ValueError("microbatch index must be nonnegative")
    settings = config.training
    if settings.min_cycles is None or settings.max_cycles is None:
        return config.model.cycles
    # copy_batch uses streams 0 and 1. Stream 2 is shared by both model variants.
    rng = np.random.default_rng([settings.seed, 2, index])
    return int(rng.integers(settings.min_cycles, settings.max_cycles, endpoint=True))
