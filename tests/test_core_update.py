"""Matched controls for the spherical recurrent core."""

from dataclasses import replace
from pathlib import Path

import pytest
import torch

from geoloop.config import Config, CoreUpdate, ModelConfig
from geoloop.model import LoopedTransformer


@pytest.mark.parametrize("task", ["copy", "register", "bracket"])
@pytest.mark.parametrize("update", ["normalized", "clipped", "mobius"])
def test_matched_configs(task: str, update: CoreUpdate) -> None:
    root = Path(__file__).resolve().parents[1] / "configs"
    control = Config.load(root / f"phase1_random_anchor_truncated_{task}_post.toml")
    config = Config.load(root / f"phase2_{task}_{update}.toml")
    assert control.model.core_update == "normalized"
    assert config == replace(control, model=replace(control.model, core_update=update))


@pytest.mark.parametrize("update", ["clipped", "mobius"])
def test_geometry_requires_spherical_state(update: CoreUpdate) -> None:
    with pytest.raises(ValueError, match="post"):
        ModelConfig(norm="pre", core_update=update)


@pytest.mark.parametrize("invalid", ["unknown", False, 1, None])
def test_invalid_core_update(invalid: object) -> None:
    with pytest.raises(ValueError, match="core_update"):
        Config.from_dict({"model": {"norm": "post", "core_update": invalid}, "training": {}})


@pytest.mark.parametrize("update", ["clipped", "mobius"])
def test_identical_initialization_and_outer_blocks(update: CoreUpdate) -> None:
    cfg = ModelConfig(norm="post", width=16, heads=2, hidden=24, context=8)
    torch.manual_seed(17)
    control = LoopedTransformer(cfg)
    torch.manual_seed(17)
    model = LoopedTransformer(replace(cfg, core_update=update))
    torch.testing.assert_close(control.state_dict(), model.state_dict(), atol=0, rtol=0)

    ids = torch.arange(8)[None, :]
    state = torch.nn.functional.normalize(model.embedding(ids), dim=-1)
    positions = model.positions.to(state)
    for base, candidate in ((control.prelude, model.prelude), (control.coda, model.coda)):
        torch.testing.assert_close(
            base(state, positions), candidate(state, positions), atol=0, rtol=0
        )
    assert not torch.allclose(control(ids), model(ids))
