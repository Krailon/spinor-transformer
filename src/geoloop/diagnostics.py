"""Optional, detached measurements of shared core cycles."""

import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Literal, TextIO

import torch
from torch import Tensor

from .checkpoint import revision
from .config import Config
from .geometry import BOOST_CAP, bounded_parameter


class CycleTrace:
    """One forward pass. Keep two directions and the anchor, never the autograd graph."""

    def __init__(self) -> None:
        self.rows: list[dict[str, Tensor | None]] = []
        self._saturation: list[Tensor] = []
        self._older: Tensor | None = None

    @torch.no_grad()
    def start(self, prelude: Tensor) -> None:
        self.rows.clear()
        self._saturation.clear()
        self.length = prelude.size(1)
        # Zero-length states have undefined directions, recorded as null at export.
        self._anchor = self._previous = prelude / prelude.norm(dim=-1, keepdim=True)
        self._older = None

    @torch.no_grad()
    def displacement(self, step: Tensor) -> None:
        """Measure the same saturated parameter used by both bounded updates."""
        ratio = bounded_parameter(step).norm(dim=-1) / BOOST_CAP
        self._saturation.append(ratio.mean())

    @torch.no_grad()
    def end_cycle(self, state: Tensor, *, spherical: bool) -> None:
        norms = state.norm(dim=-1, keepdim=True)
        direction = state / norms
        drift = (norms - 1).abs() if spherical else None
        row: dict[str, Tensor | None] = {
            "mean_norm_drift": drift.mean() if drift is not None else None,
            "max_norm_drift": drift.max() if drift is not None else None,
            "angular_step": _distance(direction, self._previous),
            "two_cycle_distance": _distance(direction, self._older)
            if self._older is not None
            else None,
            "anchor_alignment": (direction * self._anchor).sum(-1).clamp(-1, 1).mean(),
            "saturation": torch.stack(self._saturation).mean() if self._saturation else None,
            "state_grad_norm": None,
        }
        if state.requires_grad:

            def record_gradient(gradient: Tensor) -> None:
                row["state_grad_norm"] = gradient.detach().norm()

            state.register_hook(record_gradient)  # type: ignore[no-untyped-call]
        self.rows.append(row)
        self._older, self._previous = self._previous, direction
        self._saturation.clear()

    def finish(self) -> None:
        """Release token-sized tensors before accumulating the next microbatch."""
        del self._anchor, self._previous
        self._older = None


def _distance(a: Tensor, b: Tensor) -> Tensor:
    # Half the squared chord equals 1 - cosine and resolves small angular changes.
    return (0.5 * (a - b).square().sum(-1)).clamp_max(2).mean()


class DiagnosticLog:
    """Write a cycle per line with the context needed to replay its microbatch."""

    def __init__(
        self,
        output: TextIO,
        config: Config,
        checkpoint: Path,
        device: str,
        split: Literal["train", "validation"],
        checkpoint_commit: str | None = None,
    ) -> None:
        self.output = output
        self.task = config.training.task
        self.metadata = {
            "config": asdict(config),
            "checkpoint": str(checkpoint),
            "commit": revision(),
            "checkpoint_commit": checkpoint_commit,
            "split": split,
            "device": device,
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
            "cuda_build": torch.version.cuda,
            "threads": torch.get_num_threads(),
            "torch_version": torch.__version__,
        }

    def write(
        self, trace: CycleTrace, *, step: int, index: int, global_grad_norm: float | None = None
    ) -> None:
        length = (trace.length - 1) // 2
        batch = {
            **self.metadata,
            "step": step,
            "batch_index": index,
            "input_length": trace.length,
            "commands": length if self.task == "register" else None,
            "pairs": length if self.task == "bracket" else None,
            "cycles": len(trace.rows),
            "global_grad_norm": global_grad_norm,
        }
        # Transfer all scalar measurements together, avoiding a CUDA sync per field.
        scalars = [v for row in trace.rows for v in row.values() if v is not None]
        batch["dtype"] = str(scalars[0].dtype)
        values = iter(torch.stack(scalars).tolist())
        for cycle, row in enumerate(trace.rows, start=1):
            metrics = {key: next(values) if v is not None else None for key, v in row.items()}
            for key in ("angular_step", "two_cycle_distance", "anchor_alignment"):
                value = metrics[key]
                if value is not None and math.isnan(value):
                    metrics[key] = None
            record = {**batch, "cycle": cycle, **metrics}
            print(json.dumps(record, allow_nan=False), file=self.output)
        self.output.flush()


@contextmanager
def diagnostic_log(
    path: Path | None,
    config: Config,
    checkpoint: Path,
    device: str,
    split: Literal["train", "validation"],
    checkpoint_commit: str | None = None,
) -> Iterator[DiagnosticLog | None]:
    if path is None:
        yield None
        return
    if path.resolve() == checkpoint.resolve() or path.exists():
        raise SystemExit("choose a new --diagnostics-jsonl path distinct from the checkpoint")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        yield DiagnosticLog(output, config, checkpoint, device, split, checkpoint_commit)
