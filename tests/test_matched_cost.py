"""Known latency breakpoints and paired effects, without benchmark execution."""

import math
from xml.etree import ElementTree as ET

import pytest

from geoloop.aggregate import UPDATES, Row
from geoloop.curves import curve_svg
from geoloop.matched_cost import analyze, policy

SEEDS = [17, 42, 73]


def measurements(task: str = "copy", length: int = 8) -> list[Row]:
    rows: list[Row] = []
    for arm, costs in zip(UPDATES, [(1, 2, 4), (1, 3, 3), (1, 5, 3)], strict=True):
        for i, seed in enumerate(SEEDS):
            for depth, ms in zip((1, 2, 4), costs, strict=True):
                # Nonmonotone latency and deliberately worse quality at larger depths.
                latency = ms + (1 if i == 2 and arm == "mobius" else 0)
                value = {"normalized": 6, "clipped": 5, "mobius": 2 + i}[arm] + depth / 10
                rows.append(
                    {
                        "config": {
                            "model": {"core_update": arm},
                            "training": {"task": task, "seed": seed},
                        },
                        "commands": length if task == "register" else None,
                        "pairs": length if task == "bracket" else None,
                        "cycles": depth,
                        "p50_ms": latency,
                        "p95_ms": latency + 10,
                        "forward_seconds": 0.1,
                        "block_evaluations": depth * 2 + 2,
                        "peak_cuda_bytes": None,
                        "bits_per_byte": value,
                        "accuracy": 0.1,
                        "bytes_per_second": 100,
                        "exact_match": 1 - value / 10,
                        "nats_per_answer": value,
                        "answers_per_second": 25,
                    }
                )
    return rows


def test_deepest_affordable_pairs_before_reduction() -> None:
    settings = policy(["copy"], [10, 1, 2.5, 3])
    rows = measurements()
    report = analyze(rows, SEEDS, settings)
    assert analyze(rows[::-1], SEEDS, settings) == report
    assert report["verdict"] is None
    points = {p["budget_ms"]: p for p in report["groups"][0]["points"]}
    assert list(points) == [1, 2, 2.5, 3, 4, 10]
    assert points[1]["missing"] == [{"arm": "mobius", "seed": 73}]
    assert points[1]["metrics"] is None
    assert points[2.5]["metrics"] == points[2]["metrics"]
    assert points[10]["metrics"] == points[4]["metrics"]
    metrics = points[3]["metrics"]
    depths = metrics["cycles"]["arms"]
    assert depths["normalized"]["mean"] == 2
    assert depths["clipped"]["mean"] == 4  # Tied latency picks the deeper measurement.
    assert depths["mobius"]["by_seed"] == {"17": 4, "42": 4, "73": 1}
    assert metrics["p50_ms"]["arms"]["mobius"]["by_seed"] == {"17": 3, "42": 3, "73": 2}
    delta = metrics["bits_per_byte"]["paired_differences"]["mobius_minus_clipped"]
    assert delta["by_seed"] == pytest.approx({"17": -3, "42": -2, "73": -1.3})
    assert delta["mean"] == pytest.approx(-2.1)
    assert delta["standard_error"] == pytest.approx(math.sqrt(1.46 / 6))


@pytest.mark.parametrize("task", ["copy", "register", "bracket"])
def test_primary_endpoint(task: str) -> None:
    length = None if task == "copy" else 128
    rows = measurements(task, 128)
    if length:
        rows.extend(measurements(task, 8))
    gain = 2.0 if task == "copy" else 0.2
    for threshold, budget, expected in [
        (gain / 2, 4, "positive_pilot"),
        (gain, 4, "threshold_not_met"),
        (gain + 0.05, 4, "threshold_not_met"),
        (0, 1, "insufficient_coverage"),
    ]:
        settings = policy([task], task=task, length=length, budget_ms=budget, min_gain=threshold)
        report = analyze(rows, SEEDS, settings)
        assert report["verdict"]["status"] == expected
        if budget == 4:
            assert report["verdict"]["mean_gains"]["clipped"] == pytest.approx(gain)
        if length:
            assert len(report["groups"]) == 2
            assert [g["commands"] or g["pairs"] for g in report["groups"]] == [8, 128]


def test_missing_data_and_invalid_policy() -> None:
    settings = policy(["copy"])
    rows = measurements()
    with pytest.raises(ValueError, match="incomplete"):
        analyze(rows[:-1], SEEDS, settings)
    with pytest.raises(ValueError, match="duplicate"):
        analyze(rows + rows, SEEDS, settings)
    with pytest.raises(ValueError, match="positive"):
        analyze([{**rows[0], "p50_ms": 0}, *rows[1:]], SEEDS, settings)
    for bad in (-1, 0, math.nan, math.inf):
        with pytest.raises(ValueError):
            policy(["copy"], [bad])
    with pytest.raises(ValueError):
        policy(["copy"], task="copy", min_gain=0.1)
    with pytest.raises(ValueError):
        policy(["copy"], task="register", length=8, budget_ms=1, min_gain=0.01)
    with pytest.raises(ValueError):
        policy(["bracket"], task="bracket", budget_ms=1, min_gain=0.01)
    with pytest.raises(ValueError):
        policy(["copy"], task="copy", budget_ms=1, min_gain=-0.01)


@pytest.mark.parametrize("count", [1, 3])
def test_svg_uncertainty_and_constant_series(count: int) -> None:
    rows = [r for r in measurements() if r["config"]["training"]["seed"] in SEEDS[:count]]
    for row in rows:
        row["p50_ms"] = 1
        row["bits_per_byte"] = 8
    group = analyze(rows, SEEDS[:count], policy(["copy"]))["groups"][0]
    svg = curve_svg(group, count)
    assert svg == curve_svg(group, count)
    root = ET.fromstring(svg)
    assert "nan" not in svg.lower()
    assert "Bits per byte" in svg and "Möbius" in svg
    assert len(root.findall(".//{*}path[@stroke-width='2']")) == 3
    assert len(root.findall(".//{*}path[@opacity]")) == (3 if count > 1 else 0)
