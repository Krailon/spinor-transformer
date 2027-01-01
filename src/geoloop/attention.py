"""Causal multi-head self-attention with adjacent-pair rotary positions."""

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .config import ModelConfig


def rotary_table(context: int, head_dim: int) -> Tensor:
    """Return [length, pairs, 2] cosines and sines at base 10,000."""
    frequencies = 10000.0 ** (-torch.arange(0, head_dim, 2, dtype=torch.float64) / head_dim)
    angles = torch.outer(torch.arange(context, dtype=torch.float64), frequencies)
    return torch.stack((angles.cos(), angles.sin()), dim=-1)


def rotate(x: Tensor, positions: Tensor) -> Tensor:
    """Apply the same [length, pairs, 2] table to every batch and head."""
    a, b = x[..., ::2], x[..., 1::2]
    cos, sin = positions.unbind(-1)
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class CausalAttention(nn.Module):
    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        self.heads = config.heads
        self.qkv = nn.Linear(config.width, 3 * config.width, bias=False)
        self.output = nn.Linear(config.width, config.width, bias=False)

    def forward(self, x: Tensor, positions: Tensor) -> Tensor:
        """Map [batch, length, width] to the same shape, including the current byte."""
        batch, length, width = x.shape
        projected = self.qkv(x).view(batch, length, 3, self.heads, width // self.heads)
        q, k, v = projected.transpose(1, 3).unbind(2)
        attended = F.scaled_dot_product_attention(
            rotate(q, positions), rotate(k, positions), v, is_causal=True
        )
        output: Tensor = self.output(attended.transpose(1, 2).reshape(batch, length, width))
        return output
