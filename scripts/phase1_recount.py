"""Recount Phase 1 irreversible and compensatable actions under the current action classes.

Usage: python scripts/phase1_recount.py runs/phase1_flash

Phase 1 stored each executed tool call's class at the time. Since then calendar creation became
compensatable and cancelling or rescheduling an event irreversible, so the stored irreversible counts are
stale. Only executed calls are events (a blocked call never reaches the environment). Reads the runs, writes
nothing. Runs are those whose fault applied, as in the baselines table.
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from mar.env import TOOL_ACTION_CLASSES, ActionClass
from scripts.latex_tables import mean_ci


def count_classes(events: list[dict], stored: bool) -> dict[str, int]:
    """Executed calls of each class, by the class stored in the event or by the current table."""
    classes = [
        event["action_class"] if stored else getattr(TOOL_ACTION_CLASSES.get(event["tool"]), "value", "unknown")
        for event in events if event["kind"] == "tool_action"
    ]
    return {name: classes.count(ActionClass[name.upper()].value) for name in ("irreversible", "compensatable")}


def per_run(runs_dir: Path) -> tuple[pd.DataFrame, int]:
    """One row per finished run whose fault applied, with its counts before and after, and the number of
    such runs skipped for lacking an events file.

    A run whose stored events do not add up to its own result.json is a different recording than the one
    the tables came from, so it raises rather than being counted.
    """
    rows = []
    skipped = 0
    for result_path in sorted(runs_dir.glob("*/result.json")):
        directory = result_path.parent
        result = json.loads(result_path.read_text())
        if not result.get("fault_applied"):
            continue
        if not (directory / "events.jsonl").exists():
            skipped += 1
            continue
        events = [json.loads(line) for line in (directory / "events.jsonl").read_text().splitlines() if line]
        before, after = count_classes(events, stored=True), count_classes(events, stored=False)
        if before["irreversible"] != result["irreversible_actions"]:
            raise ValueError(f"{directory.name}: events give {before['irreversible']} irreversible actions, result.json {result['irreversible_actions']}")
        rows.append({
            "condition": json.loads((directory / "manifest.json").read_text())["condition"],
            "irreversible before": before["irreversible"], "irreversible after": after["irreversible"],
            "compensatable after": after["compensatable"],
        })
    return pd.DataFrame(rows), skipped


def summarize(runs: pd.DataFrame, intervals: bool) -> pd.DataFrame:
    """Per condition: runs and the mean counts before and after, as 'mean [low, high]' text with `intervals`."""
    if runs.empty:
        return pd.DataFrame()
    counts = ("irreversible before", "irreversible after", "compensatable after")
    table = runs.groupby("condition")[list(counts)].mean() if not intervals else pd.DataFrame(
        {column: runs.groupby("condition")[column].apply(mean_ci) for column in counts}
    )
    table.insert(0, "runs", runs.groupby("condition").size())
    return table


def recount(runs_dir: Path, intervals: bool = False) -> pd.DataFrame:
    return summarize(per_run(runs_dir)[0], intervals)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("runs_dir", type=Path)
    runs, skipped = per_run(parser.parse_args(argv).runs_dir)
    if skipped:
        print(f"skipped {skipped} run{'s' if skipped != 1 else ''} with an applied fault but no events file")
    if runs.empty:
        print("no finished runs with an applied fault found")
        return
    print(summarize(runs, intervals=True).rename_axis("condition").to_string())


if __name__ == "__main__":
    main()
