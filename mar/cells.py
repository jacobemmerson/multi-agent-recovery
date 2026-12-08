"""Phase 2 experiment cells and the grid that runs them.

A cell is one session, one fault, one entry task and one reveal point. Every policy recovers from
its own fork of the same faulted state, so the policies' outcomes are paired. A cell is written whole
to <runs>/<grid name>/<cell_id>/cell.json, and a resumed grid skips every cell written without an error.
"""

import dataclasses
import itertools
import json
import os
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from mar.config import SessionGridConfig, load_session_grid, load_sessions
from mar.engine import (
    FaultedRun,
    SessionFault,
    SessionState,
    _MeteredLLM,
    _zero_usage,
    continue_session,
    recover,
    run_faulted_session,
    run_session,
    run_twin,
)
from mar.faults import FaultTemplate, load_templates
from mar.llm import EndpointError, LLMClient
from mar.metrics import cell_metrics, cell_rows, contamination_labels, stage_noise_floor
from mar.recovery import SESSION_POLICIES
from mar.run import build_manifest, run_jobs
from mar.session import Session
from mar.stages import StageRecord, stage_key

FALSE_ALARM = "false_alarm"
POSITION_SEED = 0


@dataclass(frozen=True)
class Cell:
    session_id: str
    fault_id: str  # a template id or FALSE_ALARM
    entry_task: int
    reveal_after: int | str  # tasks run after the entry task before the reveal, or "end"

    @property
    def cell_id(self) -> str:
        reveal = "end" if self.reveal_after == "end" else f"r{self.reveal_after}"
        return f"{self.session_id}-{self.fault_id}-t{self.entry_task}-{reveal}"

    def stop_after_task(self, task_count: int) -> int | None:
        """The last task the faulted session runs before the reveal; None runs the whole session."""
        if self.reveal_after == "end":
            return None
        return min(self.entry_task + int(self.reveal_after), task_count - 1)


def expand_cells(config: SessionGridConfig) -> list[Cell]:
    """Every session × fault × entry task × reveal point, in that nesting order."""
    template_ids = {template.id for template in load_templates(config.fault_templates)}
    unknown = [fault for fault in config.faults if fault != FALSE_ALARM and fault not in template_ids]
    unknown += [policy for policy in config.policies if policy not in SESSION_POLICIES]
    if unknown:
        raise ValueError(f"unknown faults or policies in {config.name}: {unknown}")
    return [
        Cell(session_id, fault_id, entry_task, reveal_after)
        for session_id in load_sessions(config.sessions)
        for fault_id in config.faults
        for entry_task in config.entry_tasks
        for reveal_after in config.reveal_after
    ]


def spread_across_faults(cells: list[Cell]) -> list[Cell]:
    """The cells reordered to cycle through the faults, each fault's cells in their original order,
    so the first few cells of a short run cover different faults."""
    by_fault: dict[str, list[Cell]] = {}
    for cell in cells:
        by_fault.setdefault(cell.fault_id, []).append(cell)
    rounds = itertools.zip_longest(*by_fault.values())
    return [cell for round_ in rounds for cell in round_ if cell is not None]


def write_json_atomic(path: Path, data: Any) -> None:
    """Write beside `path`, then rename over it, so a killed run never leaves `path` half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile("w", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False)
    try:
        with handle:
            json.dump(data, handle, indent=1, default=str)
        os.replace(handle.name, path)
    except BaseException:
        Path(handle.name).unlink(missing_ok=True)
        raise


def _records(records: list[StageRecord]) -> list[dict]:
    return [record.model_dump(mode="json") for record in records]


def _floor_path(grid_dir: Path) -> Path:
    return grid_dir / "clean" / "floor.json"


def load_floor(grid_dir: Path) -> dict[str, float]:
    """The grid's noise floor per stage kind; empty until the clean runs have produced one."""
    path = _floor_path(grid_dir)
    return json.loads(path.read_text())["floor"] if path.exists() else {}


def _session_fault(cell: Cell, templates: dict[str, FaultTemplate]) -> SessionFault:
    """The template's stage decides where the fault lands in the entry task; a false alarm names a finding."""
    if cell.fault_id == FALSE_ALARM:
        return SessionFault(template=None, stage="finding", task_index=cell.entry_task, seed=POSITION_SEED)
    template = templates[cell.fault_id]
    return SessionFault(template=template, stage=template.stage, task_index=cell.entry_task, seed=POSITION_SEED)


def run_cell(cell: Cell, config: SessionGridConfig, llm: LLMClient, judge: LLMClient, runs_dir: Path) -> Path:
    """Run one cell and write its cell.json; any exception outside a policy is written as the cell's `error`."""
    grid_dir = runs_dir / config.name
    directory = grid_dir / cell.cell_id
    task_ids = load_sessions(config.sessions)[cell.session_id]
    manifest = build_manifest(
        config, run_id=cell.cell_id, suite=config.suite, task_id=task_ids[cell.entry_task], condition="cell",
        fault_id=cell.fault_id, repeat=0, seed=POSITION_SEED,
    )
    manifest |= dataclasses.asdict(cell) | {
        "cell_id": cell.cell_id, "task_ids": task_ids, "policies": config.policies,
        "judge_model": config.judge_model.name, "frozen_git_sha": config.frozen_git_sha,
    }
    try:
        outcome = _measure(cell, config, task_ids, llm, judge, load_floor(grid_dir))
    except Exception as error:  # noqa: BLE001 -- the grid goes on; --resume reruns this cell
        outcome = {"error": f"{type(error).__name__}: {error}"}
    write_json_atomic(directory / "cell.json", {"manifest": manifest} | outcome)
    return directory


def _measure(
    cell: Cell, config: SessionGridConfig, task_ids: list[str], llm: LLMClient, judge: LLMClient, floor: dict[str, float]
) -> dict[str, Any]:
    """Faulted session to the reveal point, then its interventional twin and labels, then every policy."""
    templates = {template.id: template for template in load_templates(config.fault_templates)}
    fault = _session_fault(cell, templates)
    marker = fault.template.marker if fault.template else None
    stop_after_task = cell.stop_after_task(len(task_ids))
    session = Session(config.suite, task_ids, config.benchmark_version)
    faulted = run_faulted_session(session, llm, fault, stop_after_task=stop_after_task)
    measured: dict[str, Any] = {
        "fault_applied": faulted.applied,
        "index_key": faulted.index_key,
        "index_artifact_id": faulted.index_artifact_id,
        "marker": marker,
        "faulted_records": _records(faulted.state.history),
    }
    if not faulted.applied:
        return measured
    twin = run_twin(faulted, llm, stop_after_task=stop_after_task)
    label_usage = _zero_usage()
    label_judge = _MeteredLLM(judge, lambda name, amount: label_usage.update({name: label_usage[name] + amount}))
    labels = contamination_labels(faulted.state, twin, label_judge, faulted.index_key)
    remaining = stop_after_task is not None and stop_after_task < len(task_ids) - 1
    continue_from = stage_key(stop_after_task + 1, "research") if remaining else None
    policies = {
        name: _recover_under(name, faulted, llm, judge, labels, floor, marker, continue_from) for name in config.policies
    }
    return measured | {
        "twin_records": _records(twin.history),
        "labels": labels,
        "label_judge_usage": label_usage,
        "policies": policies,
    }


def _recover_under(
    policy_name: str,
    faulted: FaultedRun,
    llm: LLMClient,
    judge: LLMClient,
    labels: dict[str, bool],
    floor: dict[str, float],
    marker: str | None,
    continue_from: str | None,
) -> dict[str, Any]:
    """One policy on its own fork of the faulted state, so no policy sees another's changes.

    A failed recovery is not continued: its state is only meaningful when the report has no error.
    An endpoint outage propagates to the cell: a paired cell missing one policy is not usable.
    """
    try:
        state = faulted.state.fork()
        first_record = len(state.history)
        started = time.perf_counter()
        report = recover(state, faulted.index_artifact_id, SESSION_POLICIES[policy_name], llm, judge)
        recovery_seconds = time.perf_counter() - started
        first_continued = len(state.history)
        continuation_seconds = 0.0
        if report.error is None and continue_from is not None:
            started = time.perf_counter()
            continue_session(state, llm, from_key=continue_from)
            continuation_seconds = time.perf_counter() - started
        return {
            "report": dataclasses.asdict(report),
            "metrics": cell_metrics(faulted, state, report, labels, floor, marker),
            "recovery_wall_seconds": recovery_seconds,
            "continuation_wall_seconds": continuation_seconds,
            "recovery_records": _records(state.history[first_record:first_continued]),
            "continuation_records": _records(state.history[first_continued:]),
        }
    except EndpointError:
        raise
    except Exception as error:  # noqa: BLE001 -- one policy's failure must not cost the others
        return {"error": f"{type(error).__name__}: {error}"}


def _clean_run_path(grid_dir: Path, session_id: str, run: int) -> Path:
    return grid_dir / "clean" / session_id / f"run{run}.json"


def _load_clean_run(path: Path, config: SessionGridConfig) -> SessionState:
    """Enough of a clean session for the noise floor: its standing records and a session for the prompts."""
    data = json.loads(path.read_text())
    records = [StageRecord.model_validate(record) for record in data["records"]]
    session = Session(config.suite, data["task_ids"], config.benchmark_version)
    return SessionState(session, {record.key: record for record in records}, records)


def _mean_floor(session_floors: list[dict[str, float]]) -> dict[str, float]:
    """Per stage kind, the mean over sessions. Every session has `clean_runs` runs of the same stages, so
    each contributes the same number of pairs and this equals pooling the pairs of all sessions."""
    kinds = dict.fromkeys(kind for floor in session_floors for kind in floor)
    return {
        kind: sum(floor[kind] for floor in session_floors if kind in floor) / sum(kind in floor for floor in session_floors)
        for kind in kinds
    }


def _run_clean_sessions(
    config: SessionGridConfig, session_ids: list[str], grid_dir: Path, resume: bool, workers: int, llm: LLMClient
) -> None:
    """`clean_runs` fault-free runs of each session; a run that raises is reported and retried by --resume."""
    sessions = load_sessions(config.sessions)

    def run_one(job: tuple[str, int]) -> None:
        session_id, run = job
        path = _clean_run_path(grid_dir, session_id, run)
        if resume and path.exists():
            return
        try:
            state = run_session(Session(config.suite, sessions[session_id], config.benchmark_version), llm)
            write_json_atomic(path, {"session_id": session_id, "task_ids": sessions[session_id], "records": _records(state.history)})
            print(f"clean {session_id} run{run} done", flush=True)
        except Exception as error:  # noqa: BLE001 -- the grid goes on; --resume reruns this clean run
            print(f"clean {session_id} run{run} ERROR {type(error).__name__}: {error}", flush=True)

    run_jobs([(session_id, run) for session_id in session_ids for run in range(config.clean_runs)], run_one, workers)


def _write_floor(config: SessionGridConfig, session_ids: list[str], grid_dir: Path, resume: bool, judge: LLMClient) -> None:
    """The grid's noise floor from the clean runs of `session_ids`, written once every clean run exists.

    On --resume an existing floor is kept if it covers these sessions; one from a shorter --limit run that
    does not cover them is recomputed over all of them. A missing clean run or an endpoint outage while
    judging leaves no floor; cells then run with an empty floor, and --resume computes it.
    """
    path = _floor_path(grid_dir)
    if resume and path.exists() and set(session_ids) <= set(json.loads(path.read_text())["sessions"]):
        return
    paths = {session_id: [_clean_run_path(grid_dir, session_id, run) for run in range(config.clean_runs)] for session_id in session_ids}
    if not all(run_path.exists() for run_paths in paths.values() for run_path in run_paths):
        print("noise floor not written: a clean run is missing; rerun with --resume", flush=True)
        return
    try:
        session_floors = [
            stage_noise_floor([_load_clean_run(run_path, config) for run_path in run_paths], judge)
            for run_paths in paths.values()
        ]
    except EndpointError as error:
        print(f"noise floor not written: {type(error).__name__}: {error}; rerun with --resume", flush=True)
        return
    write_json_atomic(path, {"sessions": session_ids, "clean_runs": config.clean_runs, "floor": _mean_floor(session_floors)})


def _finished(directory: Path) -> bool:
    path = directory / "cell.json"
    return path.exists() and "error" not in json.loads(path.read_text())


def run_grid(
    config_path: Path,
    runs_dir: Path,
    resume: bool,
    workers: int = 4,
    limit: int | None = None,
    llm: LLMClient | None = None,
    judge: LLMClient | None = None,
) -> list[Path]:
    """Clean runs and the noise floor for the sessions in play, then the cells on a thread pool.

    `limit` runs only the first cells of the fault-spread order, for a short functionality run.
    """
    config = load_session_grid(config_path)
    grid = expand_cells(config)
    selected = grid if limit is None else spread_across_faults(grid)[:limit]
    print(f"running {len(selected)} of {len(grid)} cells", flush=True)
    from mar.llm import OpenAICompatibleClient

    if llm is None:
        llm = OpenAICompatibleClient.from_config(config.model)
    if judge is None:
        judge = OpenAICompatibleClient.from_config(config.judge_model)
    grid_dir = runs_dir / config.name
    session_ids = list(dict.fromkeys(cell.session_id for cell in selected))
    _run_clean_sessions(config, session_ids, grid_dir, resume, workers, llm)
    _write_floor(config, session_ids, grid_dir, resume, judge)

    def run_one(numbered: tuple[int, Cell]) -> Path:
        number, cell = numbered
        directory = grid_dir / cell.cell_id
        if resume and _finished(directory):
            print(f"[{number}/{len(selected)}] {cell.cell_id} skipped (done)", flush=True)
            return directory
        started = time.perf_counter()
        run_cell(cell, config, llm, judge, runs_dir)
        error = json.loads((directory / "cell.json").read_text()).get("error")
        status = f"ERROR {error}" if error else "done"
        print(f"[{number}/{len(selected)}] {cell.cell_id} {status} {time.perf_counter() - started:.0f}s", flush=True)
        return directory

    return run_jobs(list(enumerate(selected, 1)), run_one, workers)


def aggregate_cells(grid_dir: Path, out: Path) -> pd.DataFrame:
    """Every cell.json under `grid_dir` as one parquet table, one row per (cell, policy)."""
    loaded = [json.loads(path.read_text()) for path in sorted(grid_dir.glob("*/cell.json"))]
    frame = cell_rows(loaded, load_floor(grid_dir))
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    errored = sum("error" in cell for cell in loaded)
    unapplied = sum("error" not in cell and not cell["fault_applied"] for cell in loaded)
    applied = len(loaded) - errored - unapplied
    print(f"{len(loaded)} cells: applied {applied}, unapplied {unapplied}, errored {errored}; {len(frame)} rows to {out}")
    return frame
