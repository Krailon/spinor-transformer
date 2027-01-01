"""Train the standalone CPU prototype on a fixed batch and check causality and norm drift."""

import argparse
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

MODES = ("post", "mobius", "spin")
D, H, T, V = 32, 4, 16, 16
scale = math.sqrt(D)


def dot(x: Tensor, y: Tensor) -> Tensor:
    return (x * y).sum(-1, keepdim=True)


def boost(s: Tensor, u: Tensor, cap: float = 0.4) -> Tensor:
    # u is the proposed residual displacement in unit-sphere coordinates.
    a = 0.5 * u
    p = a * torch.rsqrt(1 + dot(a, a) / cap**2)
    r, c = dot(p, p), dot(p, s)
    return ((1 - r) * s + 2 * (1 + c) * p) / (1 + r + 2 * c)


def rotate(s: Tensor, theta: Tensor) -> Tensor:
    x, y = s[..., 0::2], s[..., 1::2]
    c, d = theta.cos(), theta.sin()
    return torch.stack((c * x - d * y, d * x + c * y), -1).flatten(-2)


class TinyLoop(nn.Module):
    def __init__(self, mode: str = "mobius") -> None:
        super().__init__()
        if mode not in MODES:
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.embed = nn.Embedding(V, D)
        self.pos = nn.Parameter(torch.randn(T, D) * 0.1)
        self.attn = nn.MultiheadAttention(D, H, batch_first=True)
        self.ff = nn.Sequential(nn.Linear(D, 2 * D), nn.SiLU(), nn.Linear(2 * D, D))
        self.theta = nn.Parameter(torch.zeros(D // 2), requires_grad=mode == "spin")
        self.out = nn.Linear(D, V)

    def forward(self, ids: Tensor, loops: int = 3) -> tuple[Tensor, Tensor]:
        n = ids.size(1)
        mask = torch.ones(n, n, device=ids.device, dtype=torch.bool).triu(1)
        anchor = F.normalize(self.embed(ids) + self.pos[:n], dim=-1)
        s = anchor
        for _ in range(loops):
            x = scale * s
            b = self.attn(x, x, x, attn_mask=mask, need_weights=False)[0]
            u = 0.5 * (b / scale + 0.1 * anchor)
            if self.mode == "spin":
                s = rotate(s, 0.2 * self.theta.tanh())
            s = F.normalize(s + u, dim=-1) if self.mode == "post" else boost(s, u)
            u = 0.5 * self.ff(scale * s) / scale
            s = F.normalize(s + u, dim=-1) if self.mode == "post" else boost(s, u)
        return self.out(scale * s), s


def run(mode: str) -> None:
    # Reset before model construction so each mode sees the same weights and batch.
    torch.manual_seed(7)
    model = TinyLoop(mode)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005)
    ids = torch.randint(V, (8, T))
    for step in range(81):
        logits, state = model(ids)
        loss = F.cross_entropy(logits[:, :-1].reshape(-1, V), ids[:, 1:].reshape(-1))
        if step == 0:
            initial = loss.item()
        if step < 80:
            opt.zero_grad(set_to_none=True)
            torch.autograd.backward(loss)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()

    with torch.no_grad():
        changed = ids.clone()
        changed[:, 8:] = (changed[:, 8:] + 1) % V
        torch.testing.assert_close(logits[:, :8], model(changed)[0][:, :8], atol=1e-5, rtol=1e-5)
        err = (state.norm(dim=-1) - 1).abs().max().item()
        if not (err < 1e-4 and loss.item() < initial):
            raise AssertionError(f"{mode}: {initial=}, final={loss.item()}, norm error={err}")
        print(f"{mode}: loss {initial:.3f} -> {loss.item():.3f}, max norm error {err:.2e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=MODES, help="Run one update rule (default: run all three)."
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    for mode in (args.mode,) if args.mode else MODES:
        run(mode)


if __name__ == "__main__":
    main()
