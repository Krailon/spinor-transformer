"""Deterministic SVG plots for the matched-budget report, without a plotting dependency."""

import math
from xml.etree.ElementTree import Element, SubElement, tostring

from .aggregate import Row

_STYLES = {
    "normalized": ("Normalized", "#3364ac", "circle"),
    "clipped": ("Clipped", "#b64911", "square"),
    "mobius": ("Möbius", "#007764", "diamond"),
}


def _marker(parent: Element, x: float, y: float, shape: str, color: str) -> None:
    node = SubElement(parent, "g", transform=f"translate({x:.3f} {y:.3f})", fill=color)
    if shape == "circle":
        SubElement(node, "circle", r="4")
    elif shape == "square":
        SubElement(node, "rect", x="-4", y="-4", width="8", height="8")
    else:
        SubElement(node, "path", d="M0 -5L5 0L0 5L-5 0Z")


def curve_svg(group: Row, n_seeds: int) -> str:
    """Step only when an affordable depth changes. No fitted or extrapolated quality."""
    svg = Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="900",
        height="520",
        viewBox="0 0 900 520",
        role="img",
    )
    title = {
        "copy": "Delayed copy",
        "register": f"Register tracking · {group['commands']} commands",
        "bracket": f"Bracket depth · {group['pairs']} pairs",
    }[group["task"]]
    metric = group["metric"]
    label = (
        "Bits per byte · lower is better"
        if metric == "bits_per_byte"
        else "Exact match · higher is better"
    )
    SubElement(svg, "title").text = f"{title} — {label} by median latency budget"
    SubElement(svg, "rect", width="900", height="520", fill="#ffffff")
    canvas = SubElement(svg, "g", {"font-family": "DejaVu Sans, sans-serif", "fill": "#182942"})

    def text(x: float, y: float, value: str, size: int = 13, anchor: str = "start") -> None:
        SubElement(
            canvas,
            "text",
            {"x": str(x), "y": str(y), "font-size": str(size), "text-anchor": anchor},
        ).text = value

    text(36, 39, title, 23)
    text(36, 68, label, 15)
    for i, (name, color, shape) in enumerate(_STYLES.values()):
        _marker(canvas, 526 + i * 128, 35, shape, color)
        text(537 + i * 128, 40, name, 14)

    points = [p for p in group["points"] if not p["missing"]]
    budgets = [p["budget_ms"] for p in points]
    samples = [arm for p in points for arm in p["metrics"][metric]["arms"].values()]
    low = min(s["mean"] - (s["standard_error"] or 0) for s in samples)
    high = max(s["mean"] + (s["standard_error"] or 0) for s in samples)
    pad = max(1e-7, (high - low) * 0.05 or 0.01)
    scale = 10 ** math.floor(math.log10((high - low + 2 * pad) / 5))
    tick = next(scale * v for v in (1, 2, 2.5, 5, 10) if scale * v * 5 >= high - low + 2 * pad)
    low = math.floor((low - pad) / tick) * tick
    high = math.ceil((high + pad) / tick) * tick
    low = max(0.0, low)
    if metric == "exact_match":
        high = min(1.0, high)
    left, right = budgets[0], budgets[-1]
    if left == right:
        left, right = left * 0.9, right * 1.1

    def y(value: float) -> float:
        return float(410 - 310 * (value - low) / (high - low))

    for i in range(round((high - low) / tick) + 1):
        value = low + tick * i
        SubElement(canvas, "path", d=f"M110 {y(value):.3f}H854", stroke="#dbe1ea")
        text(98, y(value) + 5, f"{value:.8g}", anchor="end")
    for i in range(6):
        text(110 + 744 * i / 5, 435, f"{left + (right - left) * i / 5:.5g}", anchor="middle")
    text(482, 464, "Median full-batch latency budget (ms)", 15, "middle")
    note = (
        f"Mean ± 1 standard error across {n_seeds} seeds"
        if n_seeds > 1
        else "One seed · uncertainty unavailable"
    )
    text(482, 497, note, anchor="middle")

    for arm, (_, color, shape) in _STYLES.items():
        line = SubElement(canvas, "path", {"fill": "none", "stroke": color, "stroke-width": "2"})
        segments: list[str] = []
        previous = None
        for point in points:
            depths = point["metrics"]["cycles"]["arms"][arm]["by_seed"]
            x = 110 + 744 * (point["budget_ms"] - left) / (right - left)
            if depths == previous:
                continue
            previous = depths
            stats = point["metrics"][metric]["arms"][arm]
            avg, se = stats["mean"], stats["standard_error"]
            segments.append(f"H{x:.3f}V{y(avg):.3f}" if segments else f"M{x:.3f} {y(avg):.3f}")
            if se is not None:
                top, bottom = y(avg + se), y(avg - se)
                SubElement(
                    canvas,
                    "path",
                    stroke=color,
                    opacity="0.7",
                    d=f"M{x:.3f} {top:.3f}V{bottom:.3f}m-4 0h8M{x - 4:.3f} {top:.3f}h8",
                )
            _marker(canvas, x, y(avg), shape, color)
        end = 854 if len(budgets) > 1 else 482
        line.set("d", "".join(segments) + f"H{end}")
    return tostring(svg, encoding="unicode") + "\n"
