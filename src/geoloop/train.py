"""Fixed or random-depth FP32 training on deterministic synthetic tasks."""

import argparse
import math
import random
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

from .checkpoint import load_checkpoint, restore_rng, rng_state, save_checkpoint
from .config import Config
from .data import scored_logits, task_batch
from .diagnostics import CycleTrace, DiagnosticLog, diagnostic_log
from .loop import training_cycles
from .model import LoopedTransformer


def lr_factor(index: int, steps: int) -> float:
    """Multiplier used by zero-based optimizer update index."""
    warmup = math.ceil(0.05 * steps)
    if steps == 1:
        return 1.0
    if index < warmup:
        return (index + 1) / warmup
    progress = (min(index + 1, steps) - warmup) / (steps - warmup)
    return 0.1 + 0.45 * (1 + math.cos(math.pi * progress))


class Trainer:
    """Own one model and optimizer. Checkpoints are taken between complete updates."""

    def __init__(self, config: Config, device: str = "cpu") -> None:
        self.config = config
        self.device = torch.device(device)
        settings = config.training
        random.seed(settings.seed)
        np.random.seed(settings.seed)
        torch.manual_seed(settings.seed)
        self.model = LoopedTransformer(config.model).to(self.device)
        self.optimizer = AdamW(
            self.model.parameters(),
            lr=settings.learning_rate,
            betas=(0.9, 0.95),
            weight_decay=settings.weight_decay,
        )
        self.scheduler = LambdaLR(self.optimizer, lambda i: lr_factor(i, settings.steps))
        self.step = 0

    @property
    def cursor(self) -> int:
        """Next training microbatch index."""
        return self.step * self.config.training.accumulation

    def train_step(self, *, diagnostics: DiagnosticLog | None = None) -> float:
        """Apply one accumulated, clipped update. Return mean loss in nats per target."""
        settings = self.config.training
        if self.step >= settings.steps:
            raise ValueError("training budget exhausted")
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=self.device)
        traces: list[CycleTrace] = []
        for offset in range(settings.accumulation):
            index = self.cursor + offset
            inputs, targets = task_batch(self.config, "train", index, self.device)
            trace = CycleTrace() if diagnostics is not None else None
            logits = self.model(
                inputs,
                cycles=training_cycles(self.config, index),
                gradient_cycles=settings.gradient_cycles,
                trace=trace,
            )
            loss = F.cross_entropy(scored_logits(logits, targets), targets.reshape(-1))
            scaled = loss / settings.accumulation
            torch.autograd.backward(scaled)
            total += scaled.detach()
            if trace is not None:
                traces.append(trace)
        norm = nn.utils.clip_grad_norm_(
            self.model.parameters(), settings.clip_norm, error_if_nonfinite=True
        )
        self.optimizer.step()
        self.scheduler.step()
        self.step += 1
        if diagnostics is not None:
            global_norm = float(norm)
            for index, trace in enumerate(traces, start=self.cursor - settings.accumulation):
                diagnostics.write(trace, step=self.step, index=index, global_grad_norm=global_norm)
        return float(total.item())

    def save(self, path: Path) -> None:
        save_checkpoint(
            path,
            {
                "config": asdict(self.config),
                "model": self.model.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "scheduler": self.scheduler.state_dict(),
                "step": self.step,
                "cursor": self.cursor,
                "rng": rng_state(self.device),
            },
        )

    def resume(self, path: Path) -> None:
        state = load_checkpoint(path)
        # Omitted settings in older checkpoints resolve to their original defaults.
        if Config.from_dict(state["config"]) != self.config:
            raise ValueError("checkpoint configuration differs from the requested run")
        step = state["step"]
        if (
            not 0 <= step <= self.config.training.steps
            or state["cursor"] != step * self.config.training.accumulation
            or state["scheduler"]["last_epoch"] != step
        ):
            raise ValueError("inconsistent checkpoint step, scheduler or data cursor")
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.step = step
        restore_rng(state["rng"], self.device)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--save-every", type=int, default=100, help="Optimizer steps between saves")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--diagnostics-jsonl", type=Path, help="New file for per-cycle diagnostics")
    args = parser.parse_args()
    if args.save_every <= 0:
        parser.error("--save-every must be positive")
    if args.checkpoint.exists() and not args.resume:
        parser.error("checkpoint already exists, choose a new path or pass --resume")
    config = Config.load(args.config)
    trainer = Trainer(config, args.device)
    if args.resume:
        trainer.resume(args.checkpoint)
    with diagnostic_log(
        args.diagnostics_jsonl, config, args.checkpoint, args.device, "train"
    ) as log:
        while trainer.step < config.training.steps:
            loss = trainer.train_step(diagnostics=log)
            if trainer.step % args.save_every == 0 or trainer.step == config.training.steps:
                trainer.save(args.checkpoint)
                unit = "byte" if config.training.task == "copy" else "answer"
                print(f"step={trainer.step} loss={loss:.6f} nats/{unit}")


if __name__ == "__main__":
    main()
