"""Validated model and training settings. Lengths are in bytes."""

import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

Norm = Literal["pre", "post"]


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

    def __post_init__(self) -> None:
        if self.norm not in ("pre", "post"):
            raise ValueError("norm must be 'pre' or 'post'")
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

    def __post_init__(self) -> None:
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
        if self.training.delay > self.model.context:
            raise ValueError("delay must fit within the context")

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
