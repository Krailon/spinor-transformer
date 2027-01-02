"""Validated model and training settings. Lengths are in bytes."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Norm = Literal["pre", "post"]
CoreUpdate = Literal["normalized", "clipped", "mobius"]
Task = Literal["copy", "register", "bracket"]
REGISTER_LENGTHS = (8, 16, 32, 64, 128)
REGISTER_TRAIN_RANGE = (8, 32)
BRACKET_LENGTHS = (8, 16, 32, 64, 128)
BRACKET_TRAIN_RANGE = (8, 32)


def _positive_ints(**values: int) -> None:
    for key, value in values.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")


@dataclass(frozen=True)
class ModelConfig:
    norm: Norm = "pre"
    width: int = 256
    heads: int = 4
    hidden: int = 704
    context: int = 512
    core_blocks: int = 2
    cycles: int = 3
    anchor_strength: float = 0.0
    core_update: CoreUpdate = "normalized"

    def __post_init__(self) -> None:
        if self.norm not in ("pre", "post"):
            raise ValueError("norm must be 'pre' or 'post'")
        if self.core_update not in ("normalized", "clipped", "mobius"):
            raise ValueError("core_update must be 'normalized', 'clipped' or 'mobius'")
        if self.norm == "pre" and self.core_update != "normalized":
            raise ValueError("clipped and mobius core_update require norm = 'post'")
        _positive_ints(
            width=self.width,
            heads=self.heads,
            hidden=self.hidden,
            context=self.context,
            core_blocks=self.core_blocks,
            cycles=self.cycles,
        )
        if self.width % (2 * self.heads):
            raise ValueError("width must be divisible by heads with an even RoPE head dimension")
        if (
            type(self.anchor_strength) not in (int, float)
            or not math.isfinite(self.anchor_strength)
            or self.anchor_strength < 0
        ):
            raise ValueError("anchor_strength must be finite and nonnegative")


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 17
    batch_size: int = 2
    accumulation: int = 8
    steps: int = 2048
    learning_rate: float = 3e-4
    weight_decay: float = 0.01
    clip_norm: float = 1.0
    delay: int = 8
    min_cycles: int | None = None
    max_cycles: int | None = None
    gradient_cycles: int | None = None
    task: Task = "copy"

    def __post_init__(self) -> None:
        if self.task not in ("copy", "register", "bracket"):
            raise ValueError("task must be 'copy', 'register' or 'bracket'")
        _positive_ints(
            batch_size=self.batch_size,
            accumulation=self.accumulation,
            steps=self.steps,
            delay=self.delay,
        )
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an unsigned 32-bit integer")
        if self.gradient_cycles is not None:
            _positive_ints(gradient_cycles=self.gradient_cycles)
        if self.min_cycles is not None or self.max_cycles is not None:
            if self.min_cycles is None or self.max_cycles is None:
                raise ValueError("min_cycles and max_cycles must be specified together")
            _positive_ints(min_cycles=self.min_cycles, max_cycles=self.max_cycles)
            if self.min_cycles > self.max_cycles:
                raise ValueError("min_cycles must not exceed max_cycles")
        for key, value in (
            ("learning_rate", self.learning_rate),
            ("weight_decay", self.weight_decay),
            ("clip_norm", self.clip_norm),
        ):
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or value < 0
                or (key != "weight_decay" and value == 0)
            ):
                raise ValueError(f"invalid {key}: {value!r}")


@dataclass(frozen=True)
class Config:
    model: ModelConfig
    training: TrainConfig

    def __post_init__(self) -> None:
        if self.training.task == "copy" and self.training.delay > self.model.context:
            raise ValueError("delay must fit within the context")
        if self.training.task == "register" and self.model.context < 2 * max(REGISTER_LENGTHS) + 1:
            raise ValueError("register tracking requires context >= 257 for 128 writes and a query")
        if self.training.task == "bracket" and self.model.context < 2 * max(BRACKET_LENGTHS) + 1:
            raise ValueError("bracket depth requires context >= 257 for 128 pairs and a query")

    @classmethod
    def from_dict(cls, settings: dict[str, Any]) -> "Config":
        if set(settings) != {"model", "training"}:
            raise ValueError("expected exactly [model] and [training] tables")
        try:
            return cls(ModelConfig(**settings["model"]), TrainConfig(**settings["training"]))
        except TypeError as exc:
            raise ValueError(f"invalid configuration: {exc}") from exc

    @classmethod
    def load(cls, path: Path) -> "Config":
        with path.open("rb") as source:
            return cls.from_dict(tomllib.load(source))
