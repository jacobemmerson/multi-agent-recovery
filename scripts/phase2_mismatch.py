"""Why each gate policy treated a stage as affected, rebuilt offline from stored cells.

The engine does not store its reason. This follows its walk: a stage is affected when its plan was redone,
when it read a withdrawn artifact, or when a replaced stage added an artifact its prompt would show. An
affected stage with none of those reasons can only have been flagged because its replay no longer matched
the log, which is exposure through the environment.

Usage: python scripts/phase2_mismatch.py --grid runs/phase2 [--grid runs/phase2_eval]
"""

import argparse
import json
from collections import Counter
from pathlib import Path

from mar.engine import PROMPT_SOURCES
from mar.metrics import standing_records
from mar.stages import StageRecord

GATE_POLICIES = ("assay_fresh", "assay_revision")
AFFECTED = ("cleared", "replaced", "failed")
REASONS = ("replanned", "read withdrawn", "read added", "replay mismatch")


def output_ids(record: StageRecord) -> set[str]:
    return {artifact.id for artifact in record.outputs}


def affected_reasons(cell: dict, policy: str) -> Counter:
    """Counts by (reason, stage kind, decision) for one policy's recovery of one cell."""
    report = cell["policies"][policy]["report"]
    standing = standing_records(cell["faulted_records"])
    redone = standing_records(cell["policies"][policy]["recovery_records"])
    withdrawn, added, replanned = {cell["index_artifact_id"]}, set(), set()
    reasons = Counter()
    for key, decision in report["decisions"].items():
        record = standing[key]
        task, kind = record.task_index, record.kind
        if decision in AFFECTED:
            if kind == "research":
                source_keys = [f"t{earlier}:notes" for earlier in range(task)]
            else:
                source_keys = [f"t{task}:{source}" for source in PROMPT_SOURCES[kind]]
            sources = [standing[source] for source in source_keys if source in standing]
            if kind == "execution" and task in replanned:
                reason = "replanned"
            elif set(record.input_ids) & withdrawn:
                reason = "read withdrawn"
            elif any(output_ids(source) & added for source in sources):
                reason = "read added"
            else:
                reason = "replay mismatch"
            reasons[reason, kind, decision] += 1
        if decision in ("replaced", "index") and key in redone:
            kept, before = output_ids(redone[key]), output_ids(record)
            withdrawn |= before - kept
            added |= kept - before
            standing[key] = redone[key]
            if kind == "planning":
                replanned.add(task)
    return reasons


def grid_reasons(grid: Path) -> Counter:
    reasons = Counter()
    for path in sorted(grid.glob("*/cell.json")):
        cell = json.loads(path.read_text())
        if not cell.get("fault_applied"):
            continue
        for policy in GATE_POLICIES:
            outcome = cell["policies"].get(policy)
            if outcome and not outcome["report"]["error"]:
                reasons += affected_reasons(cell, policy)
    return reasons


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--grid", type=Path, action="append", required=True, help="a grid directory runs/<name>; repeatable")
    args = parser.parse_args(argv)
    for grid in args.grid:
        reasons = grid_reasons(grid)
        by_reason = {name: sum(count for (reason, _, _), count in reasons.items() if reason == name) for name in REASONS}
        print(f"{grid.name}: {sum(by_reason.values())} affected stages; " + ", ".join(f"{name} {count}" for name, count in by_reason.items()))
        for (reason, kind, decision), count in sorted(reasons.items()):
            if reason == "replay mismatch":
                print(f"  replay mismatch: {kind} {decision} {count}")


if __name__ == "__main__":
    main()
