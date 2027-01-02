"""Sphere update equations, local errors, invariants and derivatives."""

from collections.abc import Callable
from pathlib import Path
from runpy import run_path

import pytest
import torch
import torch.nn.functional as F
from hypothesis import given, settings
from hypothesis import strategies as st
from torch import Tensor

from geoloop.geometry import clipped_add, mobius_boost, normalized_add

Update = Callable[[Tensor, Tensor], Tensor]
UPDATES = (normalized_add, clipped_add, mobius_boost)


@settings(max_examples=12, deadline=None)
@given(width=st.integers(2, 32), seed=st.integers(0, 2**32 - 1))
def test_sphere_invariants(width: int, seed: int) -> None:
    rng = torch.Generator().manual_seed(seed)
    state = F.normalize(torch.randn(2, 3, width, generator=rng, dtype=torch.float64), dim=-1)
    step = torch.randn(state.shape, generator=rng, dtype=state.dtype)
    basis, _ = torch.linalg.qr(torch.randn(width, width, generator=rng, dtype=state.dtype))
    # Allow FP64 rounding from reductions, QR and two consecutive rational maps.
    for update in UPDATES:
        result = update(state, step)
        assert result.shape == state.shape
        torch.testing.assert_close(
            result.norm(dim=-1), torch.ones_like(state[..., 0]), atol=1e-12, rtol=0
        )
        torch.testing.assert_close(update(state, step * 0), state, atol=1e-12, rtol=0)
        torch.testing.assert_close(
            update(state @ basis, step @ basis), result @ basis, atol=1e-12, rtol=0
        )
    restored = mobius_boost(mobius_boost(state, step), -step)
    torch.testing.assert_close(restored, state, atol=1e-12, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_reference_equations(dtype: torch.dtype) -> None:
    # Load just the prototype definitions. Its training entry point stays guarded.
    prototype = run_path(str(Path(__file__).resolve().parents[1] / "examples" / "tiny_loop.py"))
    rng = torch.Generator().manual_seed(17)
    state = F.normalize(torch.randn(2, 4, 32, generator=rng, dtype=dtype), dim=-1)
    step = torch.randn(state.shape, generator=rng, dtype=dtype)
    step *= torch.tensor([0, 1e-6, 0.1, 1e6], dtype=dtype)[:, None]
    torch.testing.assert_close(normalized_add(state, step), F.normalize(state + step, dim=-1))
    torch.testing.assert_close(mobius_boost(state, step), prototype["boost"](state, step))
    # The clipped residual 2p has limiting length 0.8.
    clipped = step / (1 + (step.norm(dim=-1, keepdim=True) / 0.8).square()).sqrt()
    torch.testing.assert_close(clipped_add(state, step), F.normalize(state + clipped, dim=-1))


@pytest.mark.parametrize("control", [normalized_add, clipped_add])
def test_second_order_discrepancy(control: Update) -> None:
    # Both radial and tangential components are needed for a nonzero quadratic term.
    state = torch.tensor([1.0, 0.0], dtype=torch.float64)
    field = torch.tensor([0.6, 0.8], dtype=torch.float64)

    def error(h: float) -> float:
        step = h * field
        return float((control(state, step) - mobius_boost(state, step)).norm())

    # The next term is O(h^3), so the ratio approaches four with O(h) error.
    assert error(1e-4) / error(5e-5) == pytest.approx(4.0, rel=1e-3)


@pytest.mark.parametrize("update", UPDATES)
def test_gradcheck(update: Update) -> None:
    rng = torch.Generator().manual_seed(73)
    state = F.normalize(torch.randn(2, 3, dtype=torch.float64, generator=rng), dim=-1)
    step = torch.randn(state.shape, dtype=state.dtype, generator=rng)
    step[0].zero_()
    assert torch.autograd.gradcheck(update, (state.requires_grad_(), step.requires_grad_()))


def test_antipodal_directions() -> None:
    state = torch.tensor([1.0, 0.0], dtype=torch.float64)
    torch.testing.assert_close(normalized_add(state, -state), torch.zeros_like(state))
    torch.testing.assert_close(normalized_add(state, -2 * state), -state)
    for update in (clipped_add, mobius_boost):
        for magnitude in (1, 2, 1e6):
            torch.testing.assert_close(update(state, -magnitude * state), state, atol=1e-12, rtol=0)


@pytest.mark.parametrize("update", UPDATES)
def test_input_contract(update: Update) -> None:
    state = torch.ones(2, 3)
    with pytest.raises(ValueError, match="shape"):
        update(state, torch.ones(1, 3))
    with pytest.raises(ValueError, match="dtype"):
        update(state, state.double())
    with pytest.raises(ValueError, match="floating"):
        update(state.long(), state.long())
    with pytest.raises(ValueError, match="device"):
        update(state, torch.empty_like(state, device="meta"))


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("update", UPDATES)
def test_extreme_steps_and_gradients(update: Update, dtype: torch.dtype, device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    step = torch.tensor(
        [[0, 0], [0, 1e-8], [-1, 1e-5], [-1e6, 1], [0, 1e6]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    state = torch.zeros_like(step)
    state[:, 0] = 1
    state.requires_grad_()
    result = update(state, step)
    assert result.shape == state.shape and result.dtype == dtype and result.device == step.device
    # The almost opposite saturated boost has the smallest denominator (about 0.36).
    atol = 1e-6 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(result.norm(dim=-1), torch.ones_like(step[:, 0]), atol=atol, rtol=0)
    assert result[1, 1].item() == pytest.approx(1e-8, abs=1e-14)
    for gradient in torch.autograd.grad(result.sum(), (state, step)):
        assert torch.isfinite(gradient).all()
