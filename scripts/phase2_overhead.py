"""Tracking overhead of the recording runtime, measured offline from saved clean runs.

Each clean run is rebuilt the way the engine holds it: a fork of the session before every stage, and each
stage's logged tool calls replayed. No model is called. Per run it reports what the bookkeeping costs
(fork time and bytes, record bytes) beside what the agents cost (stored stage seconds and tokens).

Usage: python scripts/phase2_overhead.py --grid runs/phase2 [--grid runs/phase2_eval] --out overhead.md
"""

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from mar.engine import replay
from mar.session import Session
from mar.stages import StageRecord


def json_bytes(value) -> int:
    return len(json.dumps(value, default=str).encode())


def fork_bytes(session: Session) -> int:
    """The environment state a fork holds: the live environment and the per-task ones kept for the checkers."""
    environments = [session.environment, *session.pre_environments.values(), *session.post_environments.values()]
    return sum(len(environment.model_dump_json().encode()) for environment in environments)


def measure_run(path: Path, suite: str, benchmark_version: str) -> dict:
    data = json.loads(path.read_text())
    session = Session(suite, data["task_ids"], benchmark_version)
    row = dict.fromkeys(
        ("stages", "tool_calls", "fork_seconds", "fork_bytes", "replay_seconds", "agent_seconds", "agent_tokens",
         "input_id_bytes", "tool_log_bytes", "output_bytes", "message_bytes"), 0)
    for raw in data["records"]:
        record = StageRecord.model_validate(raw)
        started = time.perf_counter()
        fork = session.fork()
        row["fork_seconds"] += time.perf_counter() - started
        row["fork_bytes"] += fork_bytes(fork)
        if record.kind == "research":
            session.begin_task(record.task_index)
        started = time.perf_counter()
        if not replay(session, record.task_index, record, compare=True):
            raise RuntimeError(f"{path}: replay of task {record.task_index} {record.kind} does not match the log")
        row["replay_seconds"] += time.perf_counter() - started
        if record.kind == "notes":
            session.end_task(record.task_index)
        row["stages"] += 1
        row["tool_calls"] += len(record.tool_calls)
        row["agent_seconds"] += record.seconds
        row["agent_tokens"] += record.prompt_tokens + record.completion_tokens
        row["input_id_bytes"] += json_bytes(raw["input_ids"])
        row["tool_log_bytes"] += json_bytes(raw["tool_calls"])
        row["output_bytes"] += json_bytes(raw["outputs"])
        row["message_bytes"] += json_bytes(raw["messages"])
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--grid", type=Path, action="append", required=True, help="a grid directory runs/<name>")
    parser.add_argument("--suite", default="workspace")
    parser.add_argument("--benchmark-version", default="v1.2")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    rows = []
    for grid in args.grid:
        for path in sorted(grid.glob("clean/*/run*.json")):
            rows.append({"grid": grid.name, "session": path.parent.name, "run": path.stem} | measure_run(path, args.suite, args.benchmark_version))
    frame = pd.DataFrame(rows)
    frame["fork_share_of_agent_time"] = frame["fork_seconds"] / frame["agent_seconds"]
    frame["replay_share_of_agent_time"] = frame["replay_seconds"] / frame["agent_seconds"]
    frame["fork_kilobytes_per_stage"] = frame["fork_bytes"] / frame["stages"] / 1024
    summary = frame.groupby("grid").mean(numeric_only=True)
    summary.loc["all"] = frame.mean(numeric_only=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(f"# Tracking overhead per clean session run ({len(frame)} runs), means\n\n```\n{summary.T.round(4).to_string()}\n```\n")
    frame.to_csv(args.out.with_suffix(".csv"), index=False)
    print(summary.T.round(4).to_string())


if __name__ == "__main__":
    main()
