"""Check the backward window independently of the sampled forward depth."""

from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from torch import Tensor, nn

from geoloop.config import Config, ModelConfig
from geoloop.model import LoopedTransformer


def test_paired_gradient_configs() -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    for depth in ("fixed", "random"):
        for anchor in ("", "_anchor"):
            stem = f"phase1_{depth}{anchor}"
            baseline = "phase0" if stem == "phase1_fixed" else stem
            for norm in ("pre", "post"):
                full = Config.load(root / f"{baseline}_copy_{norm}.toml")
                truncated = Config.load(root / f"{stem}_truncated_copy_{norm}.toml")
                assert full.training.gradient_cycles is None
                assert truncated == replace(
                    full, training=replace(full.training, gradient_cycles=2)
                )


@pytest.mark.parametrize("invalid", [0, -1, True, 1.5, "2"])
def test_invalid_gradient_cycles(invalid: object) -> None:
    with pytest.raises(ValueError, match="gradient_cycles"):
        Config.from_dict({"model": {}, "training": {"gradient_cycles": invalid}})
    with pytest.raises(ValueError, match="gradient_cycles"):
        model = LoopedTransformer(ModelConfig(width=8, heads=2, hidden=12, context=4))
        model(torch.tensor([[0]]), gradient_cycles=invalid)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("cycles,window", [(1, 2), (2, 2), (3, 1), (7, 2)])
def test_gradient_window(anchor_config: Config, cycles: int, window: int, device: str) -> None:
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cfg = anchor_config.model
    model = LoopedTransformer(cfg).double().to(device)
    reference = deepcopy(model)
    ids = torch.arange(2 * cfg.context, device=device).reshape(2, cfg.context)
    prefix = max(0, cycles - window)
    grad_modes: list[bool] = []

    def observe(block: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> None:
        grad_modes.append(torch.is_grad_enabled())

    for block in model.core:
        block.register_forward_hook(observe)

    # Build the full graph in the reference and cut just the output of the
    # final prefix block. This leaves any independent anchor connection live.
    completed = 0

    def cut(block: nn.Module, inputs: tuple[Tensor, ...], output: Tensor) -> Tensor:
        nonlocal completed
        completed += 1
        return output.detach() if completed == prefix else output

    reference.core[-1].register_forward_hook(cut)
    expected = reference(ids, cycles=cycles)
    actual = model(ids, cycles=cycles, gradient_cycles=window)
    assert grad_modes == [i >= prefix for i in range(cycles) for _ in model.core]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.autograd.backward(expected.square().mean())
    torch.autograd.backward(actual.square().mean())
    for name, parameter in model.named_parameters():
        grad = parameter.grad
        if prefix and not cfg.anchor_strength and name.startswith(("embedding.", "prelude.")):
            assert grad is None
        else:
            assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
        torch.testing.assert_close(grad, reference.get_parameter(name).grad, rtol=0, atol=0)


def test_evaluation_ignores_training_window(anchor_config: Config) -> None:
    model = LoopedTransformer(anchor_config.model).eval()
    ids = torch.randint(256, (2, anchor_config.model.context))
    with torch.inference_mode():
        full = model(ids, cycles=5)
        limited = model(ids, cycles=5, gradient_cycles=2)
    torch.testing.assert_close(full, limited, rtol=0, atol=0)
    with torch.no_grad():
        assert not model.train()(ids, cycles=5, gradient_cycles=2).requires_grad
