"""Weight-tied next-byte prediction."""

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .attention import CausalAttention, rotary_table
from .config import ModelConfig
from .diagnostics import CycleTrace
from .geometry import clipped_add, mobius_boost, normalized_add

VOCAB_SIZE = 256
_SPHERE_UPDATES = {
    "normalized": normalized_add,
    "clipped": clipped_add,
    "mobius": mobius_boost,
}


class SwiGLU(nn.Module):
    def __init__(self, width: int, hidden: int) -> None:
        super().__init__()
        self.gate_up = nn.Linear(width, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, width, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        gate, up = self.gate_up(x).chunk(2, dim=-1)
        out: Tensor = self.down(F.silu(gate) * up)
        return out


class Block(nn.Module):
    """Attention then feed-forward, with a separate residual step for each field."""

    def __init__(self, config: ModelConfig, *, shared: bool = False) -> None:
        super().__init__()
        self.attention = CausalAttention(config)
        self.mlp = SwiGLU(config.width, config.hidden)
        self.spherical = config.norm == "post"
        self.sphere_update = _SPHERE_UPDATES[config.core_update] if shared else normalized_add
        self.scale = math.sqrt(config.width) if self.spherical else 1.0
        self.attn_norm = nn.Identity() if self.spherical else nn.RMSNorm(config.width)
        self.mlp_norm = nn.Identity() if self.spherical else nn.RMSNorm(config.width)

    def update(self, state: Tensor, field: Tensor, trace: CycleTrace | None = None) -> Tensor:
        if self.spherical:
            step = 0.5 * field / self.scale
            if trace is not None and self.sphere_update is not normalized_add:
                trace.displacement(step)
            return self.sphere_update(state, step)
        return state + field

    def forward(
        self,
        state: Tensor,
        positions: Tensor,
        anchor_field: Tensor | None = None,
        *,
        trace: CycleTrace | None = None,
    ) -> Tensor:
        attention = self.attention(self.scale * self.attn_norm(state), positions)
        state = self.update(state, attention, trace)
        field = self.mlp(self.scale * self.mlp_norm(state))
        if anchor_field is not None:
            field = field + anchor_field
        return self.update(state, field, trace)


class LoopedTransformer(nn.Module):
    """One untied prelude, a repeated group of blocks and one untied coda."""

    positions: Tensor

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.config = config
        self.embedding = nn.Embedding(VOCAB_SIZE, config.width)
        self.prelude = Block(config)
        self.core = nn.ModuleList(Block(config, shared=True) for _ in range(config.core_blocks))
        self.coda = Block(config)
        self.final_norm = nn.RMSNorm(config.width) if config.norm == "pre" else nn.Identity()
        self.readout = nn.Linear(config.width, VOCAB_SIZE, bias=False)
        table = rotary_table(config.context, config.width // config.heads)
        self.register_buffer("positions", table, persistent=False)

    def _run_core(
        self,
        state: Tensor,
        positions: Tensor,
        anchor_field: Tensor | None,
        cycles: int,
        trace: CycleTrace | None = None,
    ) -> Tensor:
        for _ in range(cycles):
            for block in self.core:
                state = block(state, positions, anchor_field=anchor_field, trace=trace)
            if trace is not None:
                trace.end_cycle(state, spherical=self.config.norm == "post")
        return state

    def forward(
        self,
        ids: Tensor,
        *,
        cycles: int | None = None,
        gradient_cycles: int | None = None,
        trace: CycleTrace | None = None,
    ) -> Tensor:
        """Map [B, L] IDs to [B, L, 256] logits, optionally limiting training gradients
        to the last gradient_cycles complete passes through the shared core.
        """
        if cycles is None:
            cycles = self.config.cycles
        if type(cycles) is not int or cycles <= 0:
            raise ValueError("cycles must be a positive integer")
        if gradient_cycles is not None and (
            type(gradient_cycles) is not int or gradient_cycles <= 0
        ):
            raise ValueError("gradient_cycles must be a positive integer")
        if ids.ndim != 2 or not 1 <= ids.size(1) <= self.config.context:
            raise ValueError("expected [batch, length] with length in [1, context]")
        state = self.embedding(ids)
        positions = self.positions[: ids.size(1)].to(dtype=state.dtype)
        if self.config.norm == "post":
            state = F.normalize(state, dim=-1)
        state = self.prelude(state, positions)
        if trace is not None:
            trace.start(state)
        anchor_field = None
        if self.config.anchor_strength:
            # Convert the unit direction to MLP output units once. The post update
            # converts the combined field back to sphere coordinates.
            gain = self.config.anchor_strength * math.sqrt(self.config.width)
            anchor_field = gain * F.normalize(state, dim=-1)
        if self.training and gradient_cycles is not None and gradient_cycles < cycles:
            with torch.no_grad():
                state = self._run_core(
                    state, positions, anchor_field, cycles - gradient_cycles, trace
                )
            # Cut only the recurrent path. The original anchor still links to the prelude.
            state = state.detach()
            cycles = gradient_cycles
        state = self._run_core(state, positions, anchor_field, cycles, trace)
        if trace is not None:
            trace.finish()
        state = self.coda(state, positions)
        if self.config.norm == "post":
            state = math.sqrt(self.config.width) * state
        logits: Tensor = self.readout(self.final_norm(state))
        return logits
