"""Evaluate a checkpoint at a fixed depth on deterministic validation bytes."""

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from .checkpoint import load_checkpoint
from .config import Config
from .data import copy_batch
from .model import LoopedTransformer


@dataclass(frozen=True)
class Metrics:
    nats: float
    targets: int

    @property
    def bits_per_byte(self) -> float:
        return self.nats / (self.targets * math.log(2))


@torch.inference_mode()
def evaluate(
    model: LoopedTransformer, config: Config, batches: int, *, cycles: int | None = None
) -> Metrics:
    """Score the same validation prefix on each call, without advancing training."""
    if batches < 1:
        raise ValueError("batches must be positive")
    if model.config != config.model:
        raise ValueError("evaluation model configuration mismatch")
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    nats = 0.0
    count = 0
    try:
        for index in range(batches):
            inputs, targets = copy_batch(config, "validation", index, device)
            logits = model(inputs, cycles=cycles)
            nats += F.cross_entropy(
                logits.flatten(0, 1), targets.reshape(-1), reduction="sum"
            ).item()
            count += targets.numel()
    finally:
        model.train(was_training)
    return Metrics(nats, count)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batches", type=int, default=1)
    parser.add_argument("--cycles", type=int, help="Override the checkpoint's model.cycles")
    args = parser.parse_args()
    if args.cycles is not None and args.cycles < 1:
        parser.error("--cycles must be positive")
    state = load_checkpoint(args.checkpoint)
    config = Config.from_dict(state["config"])
    model = LoopedTransformer(config.model)
    model.load_state_dict(state["model"])
    cycles = config.model.cycles if args.cycles is None else args.cycles
    metrics = evaluate(model.to(args.device), config, args.batches, cycles=cycles)
    print(f"targets={metrics.targets} bits_per_byte={metrics.bits_per_byte:.6f} cycles={cycles}")


if __name__ == "__main__":
    main()
