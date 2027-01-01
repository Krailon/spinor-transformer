"""The anchor is a fixed per-token direction with a live path back to the prelude."""

import math
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from geoloop.config import Config
from geoloop.geometry import clipped_add, mobius_boost
from geoloop.model import Block, LoopedTransformer


def test_paired_anchor_configs() -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    for norm in ("pre", "post"):
        for depth, baseline in (("fixed", "phase0"), ("random", "phase1_random")):
            control = Config.load(root / f"{baseline}_copy_{norm}.toml")
            anchored = Config.load(root / f"phase1_{depth}_anchor_copy_{norm}.toml")
            assert control.model.anchor_strength == 0
            assert anchored == replace(control, model=replace(control.model, anchor_strength=0.1))


@pytest.mark.parametrize("invalid", [True, "0.1", -0.1, float("nan"), float("inf")])
def test_invalid_strength(invalid: object) -> None:
    with pytest.raises(ValueError, match="anchor_strength"):
        Config.from_dict({"model": {"anchor_strength": invalid}, "training": {}})


def test_anchor_reuse_and_gradient(config: Config) -> None:
    cfg = replace(config.model, anchor_strength=0.2)
    model = LoopedTransformer(cfg).double()
    prelude: list[Tensor] = []
    fields: list[Tensor] = []

    def observe(
        block: nn.Module, inputs: tuple[Tensor, ...], kwargs: dict[str, Tensor], output: Tensor
    ) -> None:
        if block is model.prelude or block is model.coda:
            assert kwargs.get("anchor_field") is None
            if block is model.prelude:
                prelude.append(output)
        else:
            fields.append(kwargs["anchor_field"])

    for block in (model.prelude, *model.core, model.coda):
        block.register_forward_hook(observe, with_kwargs=True)
    logits = model(torch.randint(256, (2, cfg.context)), cycles=5)
    assert len(prelude) == 1 and len(fields) == 5 * cfg.core_blocks
    field = fields[0]
    assert all(value is field for value in fields)
    expected = F.normalize(prelude[0], dim=-1) * (cfg.anchor_strength * math.sqrt(cfg.width))
    torch.testing.assert_close(field, expected)

    # Isolate the anchor path from the ordinary recurrent path into the prelude.
    gradient = torch.autograd.grad(logits.square().mean(), field)[0]
    through_anchor = torch.autograd.grad(field, model.prelude.mlp.down.weight, gradient)[0]
    assert torch.isfinite(through_anchor).all() and through_anchor.abs().sum() > 0


def test_mlp_anchor_equations(anchor_config: Config) -> None:
    """Reference the unrolled equations independently of Block.forward and Block.update."""
    cfg = anchor_config.model
    model = LoopedTransformer(cfg).double()
    ids = torch.randint(256, (2, cfg.context))
    positions = model.positions
    state = model.embedding(ids)
    scale = math.sqrt(cfg.width)

    def update(s: Tensor, u: Tensor) -> Tensor:
        if cfg.core_update == "mobius":
            return mobius_boost(s, u)
        if cfg.core_update == "clipped":
            return clipped_add(s, u)
        return F.normalize(s + u, dim=-1)

    if cfg.norm == "post":
        state = F.normalize(state, dim=-1)
    state = model.prelude(state, positions)
    anchor = cfg.anchor_strength * F.normalize(state, dim=-1)
    for _ in range(cfg.cycles):
        for block in model.core:
            assert isinstance(block, Block)
            if cfg.norm == "post":
                attention = block.attention(scale * state, positions)
                state = update(state, 0.5 * attention / scale)
                field = block.mlp(scale * state)
                state = update(state, 0.5 * (field / scale + anchor))
            else:
                state = state + block.attention(block.attn_norm(state), positions)
                state = state + (block.mlp(block.mlp_norm(state)) + scale * anchor)
    state = model.coda(state, positions)
    expected = model.readout(scale * state if cfg.norm == "post" else model.final_norm(state))
    actual = model(ids)
    if cfg.anchor_strength:
        torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
