"""Recovery cost against checker correctness, one point per policy, one panel per correctness reading.

Usage: python scripts/phase2_figure.py --grid runs/phase2_eval [--grid ...] --out docs/figures [--escapes]
Writes cost_vs_correctness_<grid>.png and .pdf: x is agent tokens per cell, y is `recovered_correctness`
(each task as recovery left it, settle included) in one panel and `redo_correctness` (before settle) in the
other, over the complete-case fault cells (no policy failed; false alarms left out), as in the policy tables.
Bars are 95% session-bootstrap intervals on both axes. --escapes also writes the older cost_vs_escapes_<grid>
figure: agent + judge tokens against net escapes (raw without a floor), split by whether the fault propagated.
"""

import argparse
import tempfile
from pathlib import Path

import pandas as pd

from scripts import figure_style as style
from scripts.phase2_tables import complete_cases, load_grid, mean_interval, ordered_policies, propagation_parts, without_false_alarms

style.apply()
import matplotlib.pyplot as plt  # noqa: E402

PANELS = (("recovered_correctness", "Correctness as recovery left it"), ("redo_correctness", "Redo correctness, before settle"))
ESCAPE_PANELS = (("propagated", "Fault propagated"), ("ignored", "Fault ignored"))
POLICY_COLOR = {
    "none": style.GRAY, "restart_suffix": style.INK, "traced_only": style.AQUA, "exposed_only": style.AQUA,
    "assay_fresh": style.BLUE, "assay_revision": style.ORANGE,
}
SYMLOG_SPREAD = 20
POINT_FIELDS = ("panel", "policy", "x", "x_lo", "x_hi", "y", "y_lo", "y_hi")


def _policy_points(panel: str, rows: pd.DataFrame, x: str, y: str) -> list[dict]:
    points = []
    for policy in ordered_policies(rows):
        own = rows[rows["policy"] == policy]
        points.append(dict(zip(POINT_FIELDS, (panel, policy, *mean_interval(own, x), *mean_interval(own, y)))))
    return points


def points(frame: pd.DataFrame) -> pd.DataFrame:
    """Per correctness reading and policy, the mean agent tokens and correctness with intervals, over the
    complete-case fault cells."""
    faults, _ = without_false_alarms(frame)
    complete = complete_cases(faults)
    rows = [point for panel, _ in PANELS for point in _policy_points(panel, complete, "agent_tokens", panel)]
    return pd.DataFrame(rows, columns=list(POINT_FIELDS))


def escape_points(frame: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Per propagation panel and policy the mean cost (agent + judge tokens) and escapes with intervals, and
    which escapes measure was used. The panels are the policy tables' propagation split, false alarms left out."""
    measure, column = ("net", "escapes_net") if frame["escapes_net"].notna().any() else ("raw", "escapes")
    parts = propagation_parts(frame)
    rows = [point for panel, _ in ESCAPE_PANELS if panel in parts for point in _policy_points(panel, parts[panel], "recovery_tokens", column)]
    return pd.DataFrame(rows, columns=list(POINT_FIELDS)), measure


def error_bar(mean: float, low: float, high: float) -> list[list[float]]:
    """Matplotlib's [[below], [above]] lengths, never negative: a bootstrap interval of a skewed or
    degenerate sample need not contain its mean."""
    return [[max(mean - low, 0.0)], [max(high - mean, 0.0)]]


def x_scale(costs: pd.Series) -> tuple[str, float | None]:
    """Linear unless the positive costs span a factor of 20; then symlog from the smallest positive cost, so
    a policy that spends nothing still has a place on the axis."""
    positive = costs[costs > 0]
    if positive.empty or positive.max() / positive.min() < SYMLOG_SPREAD:
        return "linear", None
    return "symlog", float(positive.min())


def _draw_panels(data: pd.DataFrame, panels: tuple, xlabel: str, ylabel: str) -> plt.Figure:
    _, linthresh = x_scale(data["x"].dropna())
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.8), sharey=True, layout="constrained")
    for ax, (panel, title) in zip(axes, panels):
        for _, point in data[data["panel"] == panel].iterrows():
            if point[["x", "y"]].isna().any():
                continue
            color = POLICY_COLOR[point["policy"]]
            ax.errorbar(
                point["x"], point["y"], xerr=error_bar(point["x"], point["x_lo"], point["x_hi"]),
                yerr=error_bar(point["y"], point["y_lo"], point["y_hi"]),
                fmt="o", color=color, ecolor=color, elinewidth=0.8, markersize=4, capsize=0, zorder=3,
            )
            ax.annotate(point["policy"], (point["x"], point["y"]), xytext=(4, 4), textcoords="offset points", fontsize=6, color=style.INK)
        if linthresh is not None:
            ax.set_xscale("symlog", linthresh=linthresh)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
    axes[0].set_ylabel(ylabel)
    return fig


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    style.save(fig, path)
    plt.close(fig)


def draw(frame: pd.DataFrame, name: str, out: Path) -> None:
    fig = _draw_panels(points(frame), PANELS, "agent tokens per cell", "share of tasks passing the checker")
    for ax in fig.axes:
        ax.set_ylim(-0.05, 1.05)
    _save(fig, out / f"cost_vs_correctness_{name}.png")


def draw_escapes(frame: pd.DataFrame, name: str, out: Path) -> None:
    data, measure = escape_points(frame)
    fig = _draw_panels(data, ESCAPE_PANELS, "recovery cost per cell (agent + judge tokens)", f"{measure} escapes per cell")
    for ax in fig.axes:
        ax.axhline(0, color=style.GRAY, linewidth=0.6, zorder=1)
    _save(fig, out / f"cost_vs_escapes_{name}.png")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--grid", type=Path, action="append", required=True, help="a grid directory runs/<name>; repeatable")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--escapes", action="store_true", help="also write the cost against escapes figure")
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as scratch:
        for grid_dir in args.grid:
            grid = load_grid(grid_dir, Path(scratch))
            if grid is None:
                continue
            draw(grid.frame, grid.name, args.out)
            print(f"wrote cost_vs_correctness_{grid.name} to {args.out}")
            if args.escapes:
                draw_escapes(grid.frame, grid.name, args.out)
                print(f"wrote cost_vs_escapes_{grid.name} to {args.out}")


if __name__ == "__main__":
    main()
