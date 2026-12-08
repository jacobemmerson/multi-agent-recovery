"""Recovery cost against escapes, one point per policy, split by whether the fault propagated.

Usage: python scripts/phase2_figure.py --grid runs/phase2_eval [--grid ...] --out docs/figures
Writes cost_vs_escapes_<grid>.png and .pdf. Bars are 95% session-bootstrap intervals on both axes; y is
net escapes, or raw escapes when the grid has no noise floor.
"""

import argparse
import tempfile
from pathlib import Path

import pandas as pd

from scripts import figure_style as style
from scripts.phase2_tables import load_grid, mean_interval, ordered_policies

style.apply()
import matplotlib.pyplot as plt  # noqa: E402

PANELS = (("propagated", "Fault propagated"), ("ignored", "Fault ignored"))
POLICY_COLOR = {
    "none": style.GRAY, "restart_suffix": style.INK, "traced_only": style.AQUA, "exposed_only": style.AQUA,
    "assay_fresh": style.BLUE, "assay_revision": style.ORANGE,
}
SYMLOG_SPREAD = 20


def points(frame: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Per panel and policy the mean cost (agent + judge tokens) and escapes with intervals, and which
    escapes measure was used."""
    measure, column = ("net", "escapes_net") if frame["escapes_net"].notna().any() else ("raw", "escapes")
    rows = []
    for panel, _ in PANELS:
        in_panel = frame[frame["propagated"] == (panel == "propagated")]
        for policy in ordered_policies(in_panel):
            own = in_panel[in_panel["policy"] == policy]
            x, y = mean_interval(own, "recovery_tokens"), mean_interval(own, column)
            rows.append(dict(zip(("panel", "policy", "x", "x_lo", "x_hi", "y", "y_lo", "y_hi"), (panel, policy, *x, *y))))
    return pd.DataFrame(rows), measure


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


def draw(frame: pd.DataFrame, name: str, out: Path) -> None:
    data, measure = points(frame)
    scale, linthresh = x_scale(data["x"].dropna())
    fig, axes = plt.subplots(1, len(PANELS), figsize=(7.0, 2.8), sharey=True, layout="constrained")
    for ax, (panel, title) in zip(axes, PANELS):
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
        ax.set_xlabel("recovery cost per cell (agent + judge tokens)")
        ax.axhline(0, color=style.GRAY, linewidth=0.6, zorder=1)
    axes[0].set_ylabel(f"{measure} escapes per cell")
    out.mkdir(parents=True, exist_ok=True)
    style.save(fig, out / f"cost_vs_escapes_{name}.png")
    plt.close(fig)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--grid", type=Path, action="append", required=True, help="a grid directory runs/<name>; repeatable")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    with tempfile.TemporaryDirectory() as scratch:
        for grid_dir in args.grid:
            grid = load_grid(grid_dir, Path(scratch))
            if grid is not None:
                draw(grid.frame, grid.name, args.out)
                print(f"wrote cost_vs_escapes_{grid.name} to {args.out}")


if __name__ == "__main__":
    main()
