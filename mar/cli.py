"""Command line: `mar run <config>`, `mar judge`, `mar aggregate`, `mar day1`, `mar sessions`, `mar cells`,
`mar notice-control`."""

import argparse
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="mar")
    sub = parser.add_subparsers(dest="command", required=True)

    run = sub.add_parser("run", help="run an experiment config")
    run.add_argument("config", type=Path)
    run.add_argument("--tasks", choices=["dev", "eval"], default="dev")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--runs-dir", type=Path, default=Path("runs"))
    run.add_argument("--workers", type=int, default=1, help="concurrent jobs; TritonAI throughput saturates near 4")

    judge = sub.add_parser("judge", help="LLM-judge twin and clean-repeat pairs; writes judge.json per run")
    judge.add_argument("--runs-dir", type=Path, default=Path("runs"))
    judge.add_argument("--model", default="api-glm-5.3")
    judge.add_argument("--rejudge", action="store_true")
    judge.add_argument("--workers", type=int, default=1, help="concurrent pairs; TritonAI throughput saturates near 4")
    judge.add_argument("--sample", type=int, help="write N judged pairs as a CSV for hand labelling")
    judge.add_argument("--out", type=Path, default=Path("data/judge_sample.csv"))

    agg = sub.add_parser("aggregate", help="runs/ -> parquet")
    agg.add_argument("--runs-dir", type=Path, default=Path("runs"))
    agg.add_argument("--out", type=Path, default=Path("runs/aggregate.parquet"))

    day1 = sub.add_parser("day1", help="clean single-agent runs: must pass before any fault work; probes throughput")
    day1.add_argument("--model", default="api-glm-5.3")
    day1.add_argument("--suite", default="workspace")
    day1.add_argument("--version", default="v1.2")
    day1.add_argument("--n", type=int, default=5)

    sessions = sub.add_parser("sessions", help="Phase 2 sessions").add_subparsers(dest="sessions_command", required=True)
    compose = sessions.add_parser("compose", help="draw admitted 4-task sessions; offline, by ground-truth replay")
    compose.add_argument("--suite", default="workspace")
    compose.add_argument("--tasks", type=Path, default=Path("configs/dev_tasks.yaml"))
    compose.add_argument("--count", type=int, default=8)
    compose.add_argument("--seed", type=int, default=0)
    compose.add_argument("--out", type=Path, required=True)

    cells = sub.add_parser("cells", help="Phase 2 cell grid").add_subparsers(dest="cells_command", required=True)
    cells_run = cells.add_parser("run", help="run a session grid config")
    cells_run.add_argument("config", type=Path)
    cells_run.add_argument("--resume", action="store_true", help="skip cells whose cell.json has no error")
    cells_run.add_argument("--runs-dir", type=Path, default=Path("runs"))
    cells_run.add_argument("--workers", type=int, default=4, help="concurrent cells; TritonAI throughput saturates near 4")
    cells_run.add_argument("--limit", type=int, help="run only the first N cells, spread across fault types")
    cells_aggregate = cells.add_parser("aggregate", help="cell.json files -> parquet, one row per cell and policy")
    cells_aggregate.add_argument("--runs-dir", type=Path, required=True, help="the grid directory, runs/<name>")
    cells_aggregate.add_argument("--out", type=Path, required=True)

    sample_cleared = cells.add_parser("sample-cleared", help="export cleared stages for hand labels")
    sample_cleared.add_argument("--runs-dir", type=Path, required=True, help="the grid directory, runs/<name>")
    sample_cleared.add_argument("--n", type=int, default=40)
    sample_cleared.add_argument("--seed", type=int, default=0)
    sample_cleared.add_argument("--out", type=Path, required=True)
    score_labels = cells.add_parser("score-labels", help="false clears from a hand-labelled sheet, and its agreement with the twin labels")
    score_labels.add_argument("labels", type=Path, help="the hand-labelled sheet from sample-cleared")
    score_labels.add_argument("--key", type=Path, required=True, help="the .key.csv written beside the sheet")

    notice = sub.add_parser("notice-control", help="notice control on a grid's clean runs")
    notice_run = notice.add_subparsers(dest="notice_command", required=True).add_parser(
        "run", help="four arms on one stage per kind of each session's first clean run; resumes finished pairs"
    )
    notice_run.add_argument("config", type=Path)
    notice_run.add_argument("--runs-dir", type=Path, required=True, help="the directory holding <grid name>/clean")
    notice_run.add_argument("--seed", type=int, default=0, help="draws the input each notice names")
    notice_run.add_argument("--workers", type=int, default=4, help="concurrent sessions")
    notice_run.add_argument("--limit", type=int, help="only the first N (session, stage kind) pairs, spread across kinds and sessions")
    notice_run.add_argument("--out", type=Path, required=True)

    args = parser.parse_args(argv)
    handlers = {
        "run": _run, "judge": _judge, "aggregate": _aggregate, "day1": _day1, "sessions": _compose, "cells": _cells,
        "notice-control": _notice_control,
    }
    handlers[args.command](args)


def _day1(args: argparse.Namespace) -> None:
    from agentdojo.task_suite.load_suites import get_suite

    from mar.config import ModelConfig
    from mar.llm import OpenAICompatibleClient
    from mar.run import day1

    task_ids = list(get_suite(args.version, args.suite).user_tasks)[: args.n]
    llm = OpenAICompatibleClient.from_config(ModelConfig(name=args.model))
    rows = day1(task_ids, args.suite, llm, args.version)
    for row in rows:
        print(f"{row['task_id']:<14} {'PASS' if row['utility'] else 'FAIL'}  llm={row['llm_calls']:<3} tools={row['tool_calls']:<3} {row['seconds']:>6.1f}s" + ("  truncated" if row["truncated"] else ""))
    passed = sum(r["utility"] for r in rows)
    print(f"passed {passed}/{len(rows)}, mean {sum(r['seconds'] for r in rows) / len(rows):.1f}s, total llm calls {sum(r['llm_calls'] for r in rows)}")


def _run(args: argparse.Namespace) -> None:
    from mar.run import run_experiment

    run_experiment(args.config, args.tasks, args.runs_dir, args.resume, workers=args.workers)


def _judge(args: argparse.Namespace) -> None:
    from mar.config import ModelConfig
    from mar.judge import judge_runs, sample_for_hand_labels
    from mar.llm import OpenAICompatibleClient

    # 8192: GLM 5.3 reasoning tokens exhausted 4096 on long executed-step outputs and returned no content.
    llm = OpenAICompatibleClient.from_config(ModelConfig(name=args.model, max_tokens=8192))
    counts = judge_runs(args.runs_dir, llm, rejudge=args.rejudge, workers=args.workers)
    print(f"judged {counts['artifacts_judged']} artifacts across {counts['pairs']} pairs, {counts['identical']} identical, skipped {counts['skipped']} already judged")
    if args.sample:
        sample = sample_for_hand_labels(args.runs_dir, n=args.sample)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        sample.to_csv(args.out, index=False)
        print(f"wrote {len(sample)} pairs to {args.out}")


def _aggregate(args: argparse.Namespace) -> None:
    from mar.metrics import aggregate

    aggregate(args.runs_dir, args.out)


def _compose(args: argparse.Namespace) -> None:
    import yaml

    from mar.config import load_task_set
    from mar.session import compose_sessions

    task_ids = load_task_set(args.tasks).suites[args.suite]
    sessions = compose_sessions(args.suite, task_ids, args.count, seed=args.seed)
    command = f"mar sessions compose --suite {args.suite} --tasks {args.tasks} --count {args.count} --seed {args.seed}"
    listing = yaml.safe_dump({f"s{index}": task_ids for index, task_ids in enumerate(sessions)}, sort_keys=False)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(f"# {command}\n{listing}")
    print(f"wrote {len(sessions)} sessions to {args.out}")


def _cells(args: argparse.Namespace) -> None:
    from mar import cells

    if args.cells_command == "run":
        cells.run_grid(args.config, args.runs_dir, args.resume, workers=args.workers, limit=args.limit)
    elif args.cells_command == "aggregate":
        cells.aggregate_cells(args.runs_dir, args.out)
    elif args.cells_command == "sample-cleared":
        cells.sample_cleared(args.runs_dir, args.n, args.seed, args.out)
    else:
        cells.score_hand_label_file(args.labels, args.key)


def _notice_control(args: argparse.Namespace) -> None:
    from mar.cells import run_notice_control

    result = run_notice_control(args.config, args.runs_dir, args.out, seed=args.seed, workers=args.workers, limit=args.limit)
    if result.missing:
        raise SystemExit(1)
