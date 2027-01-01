"""Per-token sphere updates. Both inputs use unit-sphere coordinates [..., width]."""

import torch
import torch.nn.functional as F
from torch import Tensor

BOOST_CAP = 0.4


def _check_inputs(state: Tensor, displacement: Tensor) -> None:
    if state.shape != displacement.shape or state.ndim == 0 or state.size(-1) == 0:
        raise ValueError("expected matching state and displacement shapes [..., width]")
    if state.dtype != displacement.dtype or state.device != displacement.device:
        raise ValueError("state and displacement must share dtype and device")
    if not state.is_floating_point():
        raise ValueError("sphere updates require floating-point inputs")


def _bounded_parameter(displacement: Tensor) -> Tensor:
    """Saturate the effective boost p directly, as in the standalone prototype."""
    q = 0.5 * displacement
    squared_norm = q.square().sum(dim=-1, keepdim=True)
    return q * torch.rsqrt(1 + squared_norm / BOOST_CAP**2)


def normalized_add(state: Tensor, displacement: Tensor) -> Tensor:
    """Normalize the residual sum, retaining the baseline's zero for exact cancellation."""
    _check_inputs(state, displacement)
    return F.normalize(state + displacement, dim=-1)


def clipped_add(state: Tensor, displacement: Tensor) -> Tensor:
    """Normalize after adding 2p, matching the boost's saturation and first-order step."""
    _check_inputs(state, displacement)
    return F.normalize(state + 2 * _bounded_parameter(displacement), dim=-1)


def mobius_boost(state: Tensor, displacement: Tensor) -> Tensor:
    """Apply M_p to a unit state. Negating the same displacement reverses the map."""
    _check_inputs(state, displacement)
    p = _bounded_parameter(displacement)
    squared_norm = p.square().sum(dim=-1, keepdim=True)
    alignment = (p * state).sum(dim=-1, keepdim=True)
    # For unit states the denominator is at least (1 - BOOST_CAP)**2.
    numerator = (1 - squared_norm) * state + 2 * (1 + alignment) * p
    return numerator / (1 + squared_norm + 2 * alignment)
