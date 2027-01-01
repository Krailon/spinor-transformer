"""Causality, geometry, attention parity and full tied backpropagation."""

import math
from copy import deepcopy
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor, nn

from geoloop.attention import CausalAttention, rotary_table
from geoloop.config import Config, CoreUpdate, ModelConfig, Norm
from geoloop.model import Block, LoopedTransformer


def test_attention_reference() -> None:
    """Compare SDPA and its input gradient to complex RoPE and explicit masked softmax."""
    torch.manual_seed(5)
    cfg = ModelConfig(width=16, heads=2, context=5)
    attn = CausalAttention(cfg).double()
    x = torch.randn(2, 5, 16, dtype=torch.float64, requires_grad=True)
    actual = attn(x, rotary_table(5, 8))
    q, k, v = [part.reshape(2, 5, 2, 8).transpose(1, 2) for part in attn.qkv(x).chunk(3, -1)]
    angles = torch.arange(5, dtype=torch.float64)[:, None] * torch.tensor(
        [1, 0.1, 0.01, 0.001], dtype=torch.float64
    )

    def rotate_reference(t: Tensor) -> Tensor:
        pairs = torch.view_as_complex(t.reshape(2, 2, 5, 4, 2))
        return torch.view_as_real(pairs * torch.exp(1j * angles)).flatten(-2)

    scores = rotate_reference(q) @ rotate_reference(k).transpose(-1, -2) / math.sqrt(8)
    future = torch.ones(5, 5, dtype=torch.bool).triu(1)
    weights = scores.masked_fill(future, -torch.inf).softmax(-1)
    expected = attn.output((weights @ v).transpose(1, 2).reshape_as(x))
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-12)
    grad = torch.autograd.grad(actual.square().sum(), x)[0]
    ref = torch.autograd.grad(expected.square().sum(), x)[0]
    torch.testing.assert_close(grad, ref, rtol=1e-10, atol=1e-12)


def test_block_gradcheck(config: Config) -> None:
    cfg = replace(config.model, width=4, heads=1, hidden=6)
    block = Block(cfg, shared=True).double()
    state = F.normalize(torch.randn(1, 3, 4, dtype=torch.float64), dim=-1).requires_grad_()
    assert torch.autograd.gradcheck(block, (state, rotary_table(3, 4)), fast_mode=True)


def test_cycle_gradcheck(config: Config) -> None:
    """Check derivatives through a full cycle with respect to state and live anchor."""
    cfg = replace(config.model, width=4, heads=1, hidden=6)
    model = LoopedTransformer(cfg).double()
    state = F.normalize(torch.randn(1, 3, 4, dtype=torch.float64), dim=-1).requires_grad_()
    anchor = torch.randn_like(state, requires_grad=True)

    def cycle(s: Tensor, field: Tensor) -> Tensor:
        return model._run_core(s, model.positions[:3], field, cycles=1)

    assert torch.autograd.gradcheck(cycle, (state, anchor), fast_mode=True)


@pytest.mark.parametrize("strength", [0.0, 0.1])
@pytest.mark.parametrize(
    "norm,core_update",
    [("pre", "normalized"), ("post", "normalized"), ("post", "clipped"), ("post", "mobius")],
)
@settings(max_examples=8, deadline=None)
@given(split=st.integers(1, 7), cycles=st.integers(1, 8))
def test_future_bytes_cannot_change_prefix(
    strength: float, split: int, cycles: int, norm: Norm, core_update: CoreUpdate
) -> None:
    torch.manual_seed(42)
    model = LoopedTransformer(
        ModelConfig(
            norm=norm,
            core_update=core_update,
            width=8,
            heads=2,
            hidden=12,
            context=8,
            anchor_strength=strength,
        )
    )
    ids = torch.randint(256, (2, 8))
    changed = ids.clone()
    changed[:, split:] = (changed[:, split:] + 1) % 256
    logits = model(ids, cycles=cycles)
    assert logits.shape == (2, 8, 256) and logits.device == ids.device
    torch.testing.assert_close(logits[:, :split], model(changed, cycles=cycles)[:, :split])
    torch.testing.assert_close(
        logits[:, :split], model(ids[:, :split], cycles=cycles), atol=1e-5, rtol=1e-5
    )


def test_input_limits(config: Config) -> None:
    model = LoopedTransformer(config.model)
    assert model(torch.tensor([[255]])).shape == (1, 1, 256)
    for cycles in (False, 0, -1, 2.5):
        with pytest.raises(ValueError, match="cycles"):
            model(torch.tensor([[255]]), cycles=cycles)
    for shape in [(2,), (1, 0), (1, config.model.context + 1)]:
        with pytest.raises(ValueError, match="length"):
            model(torch.zeros(shape, dtype=torch.long))


@pytest.mark.parametrize("role", ["prelude", "coda"])
def test_outer_block_equations(config: Config, role: str) -> None:
    """The prelude and coda retain both original residual steps for every core update."""
    cfg = config.model
    model = LoopedTransformer(cfg).double()
    block = model.prelude if role == "prelude" else model.coda
    x = torch.randn(2, 5, cfg.width, dtype=torch.float64)
    positions = rotary_table(5, cfg.width // cfg.heads)
    if cfg.norm == "post":
        x = F.normalize(x, dim=-1)
        scale = math.sqrt(cfg.width)
        y = F.normalize(x + 0.5 * block.attention(scale * x, positions) / scale, dim=-1)
        expected = F.normalize(y + 0.5 * block.mlp(scale * y) / scale, dim=-1)
    else:
        y = x + block.attention(F.rms_norm(x, (cfg.width,)), positions)
        expected = y + block.mlp(F.rms_norm(y, (cfg.width,)))
    torch.testing.assert_close(block(x, positions), expected)


@pytest.mark.parametrize("override", [None, 7])
def test_tied_gradients_match_sum_over_untied_copies(
    anchor_config: Config, override: int | None
) -> None:
    cfg = anchor_config.model
    cycles = cfg.cycles if override is None else override
    tied = LoopedTransformer(cfg).double()
    # One long cycle with independent copies is the reference computational graph.
    untied = deepcopy(tied)
    untied.config = replace(cfg, cycles=1, core_blocks=cfg.core_blocks * cycles)
    untied.core = nn.ModuleList(deepcopy(b) for _ in range(cycles) for b in tied.core)
    calls: list[nn.Module] = []

    def record(block: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        calls.append(block)
        if cfg.norm == "post":
            for state in (inputs[0], output):
                norms = state.norm(dim=-1)
                torch.testing.assert_close(norms, torch.ones_like(norms), rtol=0, atol=1e-12)

    distinct = [tied.prelude, *tied.core, tied.coda]
    assert len(set(distinct)) == 2 + cfg.core_blocks
    for block in distinct:
        block.register_forward_hook(record)
    ids = torch.randint(256, (2, cfg.context))
    actual = tied(ids, cycles=override)
    reference = untied(ids)
    assert calls == [tied.prelude, *(list(tied.core) * cycles), tied.coda]
    torch.testing.assert_close(actual, reference)
    torch.autograd.backward(actual.square().mean())
    torch.autograd.backward(reference.square().mean())
    for p in tied.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
    for i, block in enumerate(tied.core):
        for name, param in block.named_parameters():
            grads = []
            for j in range(i, len(untied.core), cfg.core_blocks):
                grad = untied.core[j].get_parameter(name).grad
                assert grad is not None
                grads.append(grad)
            torch.testing.assert_close(param.grad, torch.stack(grads).sum(0), atol=1e-12, rtol=1e-9)
