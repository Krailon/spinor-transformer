"""Paired comparisons of measured depths under a common median latency ceiling."""

import math
from collections import defaultdict
from collections.abc import Sequence

from .aggregate import UPDATES, Row, paired_metrics
from .config import BRACKET_LENGTHS, REGISTER_LENGTHS

_LENGTHS = {"copy": (None,), "register": REGISTER_LENGTHS, "bracket": BRACKET_LENGTHS}


def policy(
    tasks: Sequence[str],
    budgets_ms: Sequence[float] = (),
    *,
    task: str | None = None,
    length: int | None = None,
    budget_ms: float | None = None,
    min_gain: float | None = None,
) -> Row:
    """Validate and serialize the analysis choices before the first job starts."""
    budgets = sorted(set(budgets_ms))
    primary = None
    if any(v is not None for v in (task, length, budget_ms, min_gain)):
        if task is None or budget_ms is None or min_gain is None:
            raise ValueError("declare --primary-task, --primary-budget-ms and --min-gain together")
        if task not in tasks or task not in _LENGTHS or length not in _LENGTHS[task]:
            raise ValueError(
                "select a scheduled primary task and a valid --primary-length (omit for copy)"
            )
        if not math.isfinite(min_gain) or min_gain < 0:
            raise ValueError("--min-gain must be finite and nonnegative")
        primary = {"task": task, "length": length, "budget_ms": budget_ms, "min_gain": min_gain}
    all_budgets = budgets if budget_ms is None else [*budgets, budget_ms]
    if any(not math.isfinite(b) or b <= 0 for b in all_budgets):
        raise ValueError("latency budgets must be finite and positive")
    return {
        "cost": "p50_ms",
        "selection": "deepest_affordable",
        "budgets_ms": budgets,
        "primary": primary,
    }


def _compare(rows: list[Row], seeds: Sequence[int], requested: set[float]) -> list[Row]:
    """Walk latency breakpoints in order, applying all ties before taking a snapshot."""
    task = rows[0]["config"]["training"]["task"]
    events: dict[float, list[Row]] = defaultdict(list)
    depths: dict[tuple[str, int], set[int]] = defaultdict(set)
    for row in rows:
        cfg = row["config"]
        key = (cfg["model"]["core_update"], cfg["training"]["seed"])
        latency = row["p50_ms"]
        if not math.isfinite(latency) or latency <= 0:
            raise ValueError("expected a finite positive p50_ms")
        if row["cycles"] in depths[key]:
            raise ValueError(f"duplicate depth for {key}")
        depths[key].add(row["cycles"])
        events[latency].append(row)
    expected = [(arm, seed) for arm in UPDATES for seed in seeds]
    if set(depths) != set(expected) or any(ds != depths[expected[0]] for ds in depths.values()):
        raise ValueError("incomplete matched-cost sweep")

    selected: dict[tuple[str, int], Row] = {}
    points = []
    for budget in sorted(events.keys() | requested):
        changed = False
        for row in events.get(budget, []):
            cfg = row["config"]
            key = (cfg["model"]["core_update"], cfg["training"]["seed"])
            if key not in selected or row["cycles"] > selected[key]["cycles"]:
                selected[key] = row
                changed = True
        missing = [
            {"arm": arm, "seed": seed} for arm, seed in expected if (arm, seed) not in selected
        ]
        if budget not in requested and (missing or not changed):
            continue
        points.append(
            {
                "budget_ms": budget,
                "missing": missing,
                "metrics": None
                if missing
                else paired_metrics(task, selected, seeds, include_depth=True),
            }
        )
    return points


def _verdict(point: Row, metric: str, threshold: float) -> Row:
    if point["missing"]:
        return {"status": "insufficient_coverage"}
    differences = point["metrics"][metric]["paired_differences"]
    direction = -1 if metric == "bits_per_byte" else 1
    gains = {
        control: direction * differences[f"mobius_minus_{control}"]["mean"]
        for control in ("normalized", "clipped")
    }
    # Equality, including floating-point noise at the threshold, does not qualify.
    passed = all(
        gain > threshold and not math.isclose(gain, threshold, rel_tol=1e-12, abs_tol=1e-15)
        for gain in gains.values()
    )
    return {
        "status": "positive_pilot" if passed else "threshold_not_met",
        "metric": metric,
        "mean_gains": gains,
    }


def analyze(rows: Sequence[Row], seeds: Sequence[int], settings: Row) -> Row:
    """Keep each task and length independent. Only the declared endpoint can yield a verdict."""
    grouped: dict[tuple[str, int | None, int | None], list[Row]] = defaultdict(list)
    for row in rows:
        task = row["config"]["training"]["task"]
        grouped[task, row.get("commands"), row.get("pairs")].append(row)
    if not grouped or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("expected nonempty measurements and distinct seeds")

    primary = settings["primary"]
    verdict = None
    groups = []
    for (task, commands, pairs), measurements in sorted(grouped.items()):
        length = commands or pairs
        metric = "bits_per_byte" if task == "copy" else "exact_match"
        is_primary = primary and task == primary["task"] and length == primary["length"]
        requested = set(settings["budgets_ms"])
        if is_primary:
            requested.add(primary["budget_ms"])
        points = _compare(measurements, seeds, requested)
        if is_primary:
            endpoint = next(p for p in points if p["budget_ms"] == primary["budget_ms"])
            verdict = _verdict(endpoint, metric, primary["min_gain"])
        groups.append(
            {
                "task": task,
                "commands": commands,
                "pairs": pairs,
                "metric": metric,
                "curve": f"{task}-{length}.svg" if length else "copy.svg",
                "points": points,
            }
        )
    if primary and verdict is None:
        raise ValueError("missing primary task or difficulty")
    return {"policy": settings, "seeds": list(seeds), "verdict": verdict, "groups": groups}
