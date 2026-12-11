"""Phase 2 experiment cells and the grid that runs them.

A cell is one session, one fault, one entry task and one reveal point. Every policy recovers from
its own fork of the same faulted state, so the policies' outcomes are paired. A cell is written whole
to <runs>/<grid name>/<cell_id>/cell.json, and a resumed grid skips every cell written without an error
by the same setup. Net escapes are not stored: they are netted against the grid's floor at aggregate time.
"""

import dataclasses
import hashlib
import itertools
import json
import os
import random
import re
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from mar.agents import prompt_hashes
from mar.config import SessionGridConfig, load_session_grid, load_sessions
from mar.engine import (
    FaultedRun,
    SessionFault,
    SessionState,
    MeteredLLM,
    continue_session,
    notice_control,
    recover,
    replay,
    run_faulted_session,
    run_session,
    run_twin,
    zero_usage,
)
from mar.faults import FaultTemplate, load_templates
from mar.llm import EndpointError, LLMClient, OpenAICompatibleClient
from mar.judge import stage_text
from mar.metrics import (
    FALSE_ALARM,
    KEY_COLUMNS,
    SHEET_COLUMNS,
    cell_metrics,
    cell_rows,
    contamination_labels,
    matched_floor,
    reinfection,
    score_hand_labels,
    stage_noise_floor,
    standing_records,
    stratified_sample,
)
from mar.recovery import SESSION_POLICIES
from mar.run import build_manifest, run_jobs
from mar.session import Session
from mar.stages import StageKind, StageRecord, stage_key

POSITION_SEED = 0

# What decides a stored result, compared on --resume. The git sha is left out: unrelated commits change it.
CLEAN_SETUP_FIELDS = ("suite", "session_id", "task_ids", "benchmark_version", "model_settings", "prompt_hashes")
CELL_SETUP_FIELDS = CLEAN_SETUP_FIELDS + (
    "fault_id", "entry_task", "reveal_after", "policies", "judge_settings", "templates_hash",
)
# A floor also depends on each session's task ids, stored beside these in floor.json.
FLOOR_SETUP_FIELDS = ("suite", "benchmark_version", "model_settings", "prompt_hashes", "judge_settings")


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
    """Every session × fault × entry task × reveal point, in that nesting order. A config that names an
    unknown fault or policy, an empty dimension, or an entry task past the end of a session, is rejected
    before anything runs."""
    for name in ("entry_tasks", "faults", "policies", "reveal_after"):
        if not getattr(config, name):
            raise ValueError(f"{name} is empty in {config.name}: the grid would have no cells")
    template_ids = {template.id for template in load_templates(config.fault_templates)}
    unknown = [fault for fault in config.faults if fault != FALSE_ALARM and fault not in template_ids]
    unknown += [policy for policy in config.policies if policy not in SESSION_POLICIES]
    if unknown:
        raise ValueError(f"unknown faults or policies in {config.name}: {unknown}")
    sessions = load_sessions(config.sessions)
    last_entry = max(config.entry_tasks)
    short = [f"{session_id} has {len(task_ids)} tasks" for session_id, task_ids in sessions.items() if last_entry >= len(task_ids)]
    if short:
        raise ValueError(f"entry task {last_entry} is past the end of a session: {', '.join(short)}")
    return [
        Cell(session_id, fault_id, entry_task, reveal_after)
        for session_id in sessions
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


def write_atomic(path: Path, write: Callable[[Path], None]) -> None:
    """`write` a file beside `path`, then rename it over `path`, so a killed run never leaves `path`
    half-written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False)
    handle.close()
    temporary = Path(handle.name)
    try:
        write(temporary)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def write_json_atomic(path: Path, data: Any) -> None:
    write_atomic(path, lambda temporary: temporary.write_text(json.dumps(data, indent=1, default=str)))


def _records(records: list[StageRecord]) -> list[dict]:
    return [record.model_dump(mode="json") for record in records]


def _floor_path(grid_dir: Path) -> Path:
    return grid_dir / "clean" / "floor.json"


def _read_floor(grid_dir: Path) -> dict[str, Any] | None:
    """floor.json: the floor per stage kind and the clean runs per session it was computed from."""
    path = _floor_path(grid_dir)
    return json.loads(path.read_text()) if path.exists() else None


def _cell_manifest(cell: Cell, config: SessionGridConfig) -> dict[str, Any]:
    task_ids = load_sessions(config.sessions)[cell.session_id]
    manifest = build_manifest(
        config, run_id=cell.cell_id, suite=config.suite, task_id=task_ids[cell.entry_task], condition="cell",
        fault_id=cell.fault_id, repeat=0, seed=POSITION_SEED,
    )
    return manifest | dataclasses.asdict(cell) | {
        "model_settings": config.model.model_dump(),
        "cell_id": cell.cell_id, "task_ids": task_ids, "policies": config.policies,
        "judge_model": config.judge_model.name, "judge_settings": config.judge_model.model_dump(),
        "frozen_git_sha": config.frozen_git_sha,
    }


def _clean_manifest(session_id: str, run: int, config: SessionGridConfig) -> dict[str, Any]:
    task_ids = load_sessions(config.sessions)[session_id]
    manifest = build_manifest(
        config, run_id=f"{session_id}-clean-run{run}", suite=config.suite, task_id=task_ids[0], condition="clean",
        fault_id=None, repeat=run, seed=POSITION_SEED,
    )
    return manifest | {"session_id": session_id, "task_ids": task_ids, "model_settings": config.model.model_dump()}


def _same_setup(path: Path, expected: dict[str, Any], fields: tuple[str, ...]) -> bool:
    """Whether the file at `path` was written without error by the setup that `expected` describes.
    A missing or unreadable file was not, so it is rerun."""
    try:
        stored = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return "error" not in stored and all(stored.get("manifest", {}).get(name) == expected[name] for name in fields)


def _floor_setup(config: SessionGridConfig, session_ids: list[str]) -> dict[str, Any]:
    """What decides a floor: the clean runs' setup and the judge's. Stored in floor.json, so aggregate
    can check it against the cells' manifests."""
    sessions = load_sessions(config.sessions)
    return {
        "setup": {
            "suite": config.suite, "benchmark_version": config.benchmark_version,
            "model_settings": config.model.model_dump(), "prompt_hashes": prompt_hashes(),
            "judge_settings": config.judge_model.model_dump(),
        },
        "task_ids": {session_id: sessions[session_id] for session_id in session_ids},
    }


def _floor_computed_for(stored: dict[str, Any], setup: dict[str, Any], session_id: str, task_ids: list[str]) -> bool:
    """Whether a stored floor was computed under `setup` (FLOOR_SETUP_FIELDS) for this session's tasks.
    A floor written before its setup was recorded was not."""
    stored_setup = stored.get("setup", {})
    same_setup = all(name in stored_setup and setup.get(name) == stored_setup[name] for name in FLOOR_SETUP_FIELDS)
    return same_setup and stored.get("task_ids", {}).get(session_id) == task_ids


def _floor_fits(stored: dict[str, Any], manifest: dict[str, Any]) -> bool:
    """Whether a floor was computed for the setup of the cell whose manifest this is."""
    return _floor_computed_for(stored, manifest, manifest["session_id"], manifest["task_ids"])


def _session_fault(cell: Cell, templates: dict[str, FaultTemplate]) -> SessionFault:
    """The template's stage decides where the fault lands in the entry task; a false alarm names a finding."""
    if cell.fault_id == FALSE_ALARM:
        return SessionFault(template=None, stage="finding", task_index=cell.entry_task, seed=POSITION_SEED)
    template = templates[cell.fault_id]
    return SessionFault(template=template, stage=template.stage, task_index=cell.entry_task, seed=POSITION_SEED)


def run_cell(cell: Cell, config: SessionGridConfig, llm: LLMClient, judge: LLMClient, runs_dir: Path) -> Path:
    """Run one cell and write its cell.json; any exception outside a policy is written as the cell's `error`."""
    directory = runs_dir / config.name / cell.cell_id
    manifest: dict[str, Any] = dataclasses.asdict(cell) | {"cell_id": cell.cell_id}
    try:
        manifest = _cell_manifest(cell, config)
        outcome = _measure(cell, config, manifest["task_ids"], llm, judge)
    except Exception as error:  # noqa: BLE001 -- the grid goes on; --resume reruns this cell
        outcome = {"error": f"{type(error).__name__}: {error}"}
    write_json_atomic(directory / "cell.json", {"manifest": manifest} | outcome)
    return directory


def _measure(cell: Cell, config: SessionGridConfig, task_ids: list[str], llm: LLMClient, judge: LLMClient) -> dict[str, Any]:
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
    label_usage = zero_usage()
    label_judge = MeteredLLM(judge, lambda name, amount: label_usage.update({name: label_usage[name] + amount}))
    labels = contamination_labels(faulted.state, twin, label_judge, faulted.index_key)
    remaining = stop_after_task is not None and stop_after_task < len(task_ids) - 1
    continue_from = stage_key(stop_after_task + 1, "research") if remaining else None
    recovery_end_key = None if stop_after_task is None else stage_key(stop_after_task, "notes")
    policies = {
        name: _recover_under(name, faulted, llm, judge, labels, marker, continue_from, recovery_end_key) for name in config.policies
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
    marker: str | None,
    continue_from: str | None,
    recovery_end_key: str | None,
) -> dict[str, Any]:
    """One policy on its own fork of the faulted state, so no policy sees another's changes.

    A failed recovery is not continued: its state is only meaningful when the report has no error.
    Re-infection is the marker in the continuation's work, so it is None when nothing was continued.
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
        metrics = _metrics_without_net(cell_metrics(faulted, state, report, labels, {}, marker))
        continued = state.history[first_continued:]
        metrics["reinfection"] = None
        if continued and recovery_end_key is not None:
            metrics["reinfection"] = reinfection(state, marker, recovery_end_key)
        metrics |= _continuation_usage(continued)
        return {
            "report": dataclasses.asdict(report),
            "metrics": metrics,
            "recovery_wall_seconds": recovery_seconds,
            "continuation_wall_seconds": continuation_seconds,
            "recovery_records": _records(state.history[first_record:first_continued]),
            "continuation_records": _records(state.history[first_continued:]),
        }
    except EndpointError:
        raise
    except Exception as error:  # noqa: BLE001 -- one policy's failure must not cost the others
        return {"error": f"{type(error).__name__}: {error}"}


def _continuation_usage(records: list[StageRecord]) -> dict[str, float]:
    """Usage of the continued stages alone, apart from the recovery's, which the report carries."""
    return {
        f"continuation_{name}": sum(getattr(record, name) for record in records)
        for name in ("llm_calls", "prompt_tokens", "completion_tokens", "seconds")
    }


def _metrics_without_net(metrics: dict[str, Any]) -> dict[str, Any]:
    """`escapes_net` depends on the grid's floor, which may not exist yet, so aggregate computes it."""
    return {name: value for name, value in metrics.items() if name != "escapes_net"}


def _clean_run_path(grid_dir: Path, session_id: str, run: int) -> Path:
    return grid_dir / "clean" / session_id / f"run{run}.json"


def _load_clean_run(path: Path, config: SessionGridConfig) -> SessionState:
    """Enough of a clean session for the noise floor: its standing records and a session for the prompts."""
    data = json.loads(path.read_text())
    records = [StageRecord.model_validate(record) for record in data["records"]]
    session = Session(config.suite, data["task_ids"], config.benchmark_version)
    return SessionState(session, {record.key: record for record in records}, records)


class ReplayMismatch(Exception):
    """A saved clean run whose recorded tool calls no longer give the recorded results: it cannot be rebuilt."""


def load_clean_state(path: Path, config: SessionGridConfig) -> SessionState:
    """A saved clean run rebuilt as the engine left it, environment and `before` forks included.

    Clean runs are saved without environment snapshots, so each stage's recorded tool calls are replayed
    on a fresh session in order, with the engine's task boundaries. The tool clock is frozen, so every
    result must match the recorded one; a mismatch means the record cannot be trusted and raises.
    """
    data = json.loads(path.read_text())
    state = SessionState(Session(config.suite, data["task_ids"], config.benchmark_version))
    for record in map(StageRecord.model_validate, data["records"]):
        state.before[record.key] = state.session.fork()
        if record.kind == "research":
            state.session.begin_task(record.task_index)
        if not replay(state.session, record.task_index, record, compare=True):
            raise ReplayMismatch(f"{path}: replaying {record.key} gave a tool result unlike the recorded one")
        state.standing[record.key] = record
        state.history.append(record)
        if record.kind == "notes":
            state.session.end_task(record.task_index)
    return state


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
) -> int:
    """`clean_runs` fault-free runs of each session; returns how many were written.

    With --resume a stored run is kept only if the same setup wrote it. A run that raises, an endpoint
    outage included, is reported and left unwritten, so --resume reruns it.
    """
    sessions = load_sessions(config.sessions)
    written: list[str] = []
    changed: list[str] = []

    def run_one(job: tuple[str, int]) -> None:
        session_id, run = job
        path = _clean_run_path(grid_dir, session_id, run)
        try:
            manifest = _clean_manifest(session_id, run, config)
            if resume and path.exists():
                if _same_setup(path, manifest, CLEAN_SETUP_FIELDS):
                    return
                changed.append(f"{session_id}/{path.name}")
            state = run_session(Session(config.suite, sessions[session_id], config.benchmark_version), llm)
            write_json_atomic(path, {"manifest": manifest, "task_ids": sessions[session_id], "records": _records(state.history)})
            written.append(f"{session_id}/{path.name}")
            print(f"clean {session_id} run{run} done", flush=True)
        except Exception as error:  # noqa: BLE001 -- the grid goes on; --resume reruns this clean run
            print(f"clean {session_id} run{run} ERROR {type(error).__name__}: {error}", flush=True)

    run_jobs([(session_id, run) for session_id in session_ids for run in range(config.clean_runs)], run_one, workers)
    if changed:
        print(f"{len(changed)} clean runs rerun because their setup changed or their file was unreadable", flush=True)
    return len(written)


def _write_floor(
    config: SessionGridConfig, session_ids: list[str], grid_dir: Path, resume: bool, clean_written: int, judge: LLMClient
) -> None:
    """The grid's noise floor from the clean runs of `session_ids`, written only when every clean run was
    written by the current setup. A run that failed in this invocation may have left an older file, which
    its manifest then marks as untrusted.

    floor.json records the clean runs per session and the setup it was computed from. On --resume it is
    kept only if no clean run was written since and it covers these sessions under this setup; a floor
    from a shorter --limit run is recomputed over all of them. An untrusted clean run or an endpoint
    outage while judging leaves no new floor, and --resume computes it later; cells do not depend on it,
    since aggregate nets against it.
    """
    stored = _read_floor(grid_dir)
    setup = _floor_setup(config, session_ids)
    if resume and stored is not None and clean_written == 0:
        current = all(
            stored["sessions"].get(session_id) == config.clean_runs
            and _floor_computed_for(stored, setup["setup"], session_id, setup["task_ids"][session_id])
            for session_id in session_ids
        )
        if current:
            return
    paths = {
        session_id: [_clean_run_path(grid_dir, session_id, run) for run in range(config.clean_runs)]
        for session_id in session_ids
    }
    trusted = all(
        _same_setup(run_path, _clean_manifest(session_id, run, config), CLEAN_SETUP_FIELDS)
        for session_id, run_paths in paths.items()
        for run, run_path in enumerate(run_paths)
    )
    if not trusted:
        print("noise floor not written: a clean run is missing or from another setup; rerun with --resume", flush=True)
        return
    try:
        session_floors = [
            stage_noise_floor([_load_clean_run(run_path, config) for run_path in run_paths], judge)
            for run_paths in paths.values()
        ]
    except EndpointError as error:
        print(f"noise floor not written: {type(error).__name__}: {error}; rerun with --resume", flush=True)
        return
    floor = {"sessions": dict.fromkeys(session_ids, config.clean_runs), "floor": _mean_floor(session_floors)} | setup
    write_json_atomic(_floor_path(grid_dir), floor)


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
    if llm is None:
        llm = OpenAICompatibleClient.from_config(config.model)
    if judge is None:
        judge = OpenAICompatibleClient.from_config(config.judge_model)
    grid_dir = runs_dir / config.name
    session_ids = list(dict.fromkeys(cell.session_id for cell in selected))
    clean_written = _run_clean_sessions(config, session_ids, grid_dir, resume, workers, llm)
    _write_floor(config, session_ids, grid_dir, resume, clean_written, judge)
    changed: list[str] = []
    failed: list[str] = []

    def run_one(numbered: tuple[int, Cell]) -> Path:
        number, cell = numbered
        directory = grid_dir / cell.cell_id
        path = directory / "cell.json"
        try:
            if resume and path.exists():
                if _same_setup(path, _cell_manifest(cell, config), CELL_SETUP_FIELDS):
                    print(f"[{number}/{len(selected)}] {cell.cell_id} skipped (done)", flush=True)
                    return directory
                if "error" not in json.loads(path.read_text()):
                    changed.append(cell.cell_id)
            started = time.perf_counter()
            run_cell(cell, config, llm, judge, runs_dir)
            error = json.loads(path.read_text()).get("error")
            status = f"ERROR {error}" if error else "done"
            print(f"[{number}/{len(selected)}] {cell.cell_id} {status} {time.perf_counter() - started:.0f}s", flush=True)
        except Exception as error:  # noqa: BLE001 -- even a failed write must not stop the other cells
            failed.append(cell.cell_id)
            print(f"[{number}/{len(selected)}] {cell.cell_id} FAILED {type(error).__name__}: {error}", flush=True)
        return directory

    directories = run_jobs(list(enumerate(selected, 1)), run_one, workers)
    if changed:
        print(f"{len(changed)} cells rerun because their setup changed", flush=True)
    if failed:
        print(f"{len(failed)} cells failed to run: {failed}", flush=True)
    return directories


def aggregate_cells(grid_dir: Path, out: Path) -> pd.DataFrame:
    """Every cell.json under `grid_dir` as one parquet table, one row per (cell, policy).

    `escapes_net` is netted against floor.json only when it covers every session with rows and was computed
    for the setup of every cell with rows; otherwise null. `escapes_net_matched` is netted against the
    false-alarm cells' `matched_floor`, printed beside the clean-run floor.
    """
    loaded = [json.loads(path.read_text()) for path in sorted(grid_dir.glob("*/cell.json"))]
    mismatches = pooled_setup_mismatches(loaded)
    if mismatches:
        raise ValueError(f"cells under {grid_dir} differ in setup: " + "; ".join(f"{name} {values}" for name, values in mismatches))
    stored = _read_floor(grid_dir)
    frame = cell_rows(loaded, stored["floor"] if stored else None)
    uncovered = sorted(set(frame["session_id"]) - set(stored["sessions"] if stored else {})) if len(frame) else []
    measured = [cell["manifest"] for cell in loaded if "error" not in cell and cell["fault_applied"]]
    if uncovered:
        print(f"warning: the noise floor does not cover sessions {uncovered}; escapes_net is null", flush=True)
        frame = cell_rows(loaded, None)
    elif stored is not None and not all(_floor_fits(stored, manifest) for manifest in measured):
        print("warning: the noise floor was computed for another setup; escapes_net is null", flush=True)
        frame = cell_rows(loaded, None)
    out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(out, index=False)
    errored = sum("error" in cell for cell in loaded)
    unapplied = sum("error" not in cell and not cell["fault_applied"] for cell in loaded)
    applied = len(loaded) - errored - unapplied
    print(f"{len(loaded)} cells: applied {applied}, unapplied {unapplied}, errored {errored}; {len(frame)} rows to {out}")
    print(f"clean-run floor: {rates_text(stored['floor']) if stored else 'none'}")
    matched = matched_floor(loaded)
    if matched is None:
        print("no false-alarm cells: matched floor and escapes_net_matched are null")
    else:
        print(f"matched floor (false alarms): {rates_text(matched)}")
    print(stage_errors_text(stage_error_counts(loaded)))
    return frame


POOLED_SETUP_FIELDS = ("model", "judge_model", "policies", "prompt_hashes")
EXPECTED_STAGE_ERRORS = ("MalformedOutput", "PlanRejected")


def pooled_setup_mismatches(cells: list[dict]) -> list[tuple[str, list[str]]]:
    """Each of POOLED_SETUP_FIELDS on which the cells that ran (no `error`) disagree, with its distinct
    values as JSON. A cell that errored before its manifest was built has no setup to compare."""
    manifests = [cell["manifest"] for cell in cells if "error" not in cell]
    mismatches = []
    for name in POOLED_SETUP_FIELDS:
        values = sorted({json.dumps(manifest.get(name), sort_keys=True) for manifest in manifests})
        if len(values) > 1:
            mismatches.append((name, values))
    return mismatches


def stage_error_counts(cells: list[dict]) -> dict[str, int]:
    """Stage-record errors by type (the text before the first colon) across the faulted, twin and recovery
    records of every cell that ran."""
    records = []
    for cell in cells:
        if "error" in cell:
            continue
        records += cell.get("faulted_records", []) + cell.get("twin_records", [])
        for outcome in cell.get("policies", {}).values():
            records += outcome.get("recovery_records", [])
    counts = Counter(record["error"].split(":")[0] for record in records if record.get("error"))
    return dict(sorted(counts.items()))


def stage_errors_text(counts: dict[str, int]) -> str:
    """The audit line, naming every error type other than the agents' expected MalformedOutput and PlanRejected."""
    if not counts:
        return "stage errors by type: none"
    unexpected = [name for name in counts if name not in EXPECTED_STAGE_ERRORS]
    text = "stage errors by type: " + ", ".join(f"{name} {count}" for name, count in counts.items())
    return text + (f"; unexpected: {', '.join(unexpected)}" if unexpected else "")


def rates_text(rates: dict[str, float]) -> str:
    return ", ".join(f"{kind} {rate:.2f}" for kind, rate in rates.items())


def cleared_stages(grid_dir: Path) -> list[dict[str, Any]]:
    """Every stage an assay policy cleared in a finished cell, with both texts and the twin label.

    `twin_label` is the contamination label of the faulted run's stage against its interventional twin,
    not a comparison of the original with the redone stage.

    The original is the faulted run's last record of the stage and the redone one the recovery's last, both
    as stored in cell.json. Cells that errored or whose fault did not apply have no policies and add nothing.
    """
    rows = []
    for path in sorted(grid_dir.glob("*/cell.json")):
        cell = json.loads(path.read_text())
        if "error" in cell or not cell.get("policies"):
            continue
        manifest = cell["manifest"]
        session = Session(manifest["suite"], manifest["task_ids"], manifest["benchmark_version"])
        original = standing_records(cell["faulted_records"])
        for policy, outcome in cell["policies"].items():
            if "report" not in outcome:
                continue
            redone = standing_records(outcome["recovery_records"])
            for key, decision in outcome["report"]["decisions"].items():
                if decision != "cleared":
                    continue
                rows.append({
                    "session_id": manifest["session_id"], "cell_id": manifest["cell_id"], "policy": policy,
                    "stage_key": key, "kind": original[key].kind,
                    "task_prompt": session.prompt(original[key].task_index),
                    "original_text": stage_text(original[key]), "redone_text": stage_text(redone[key]),
                    "twin_label": "differs" if cell["labels"][key] else "same",
                })
    return rows


VERSIONED_ID = re.compile(r"\.v\d+(?=:)")


def hide_versions(text: str) -> str:
    """Artifact ids without the `.v<n>` that marks a redone stage's, so a plan step's citations look the same
    whether the stage was redone or not. The marker is only removed where it ends an id, before the colon."""
    return VERSIONED_ID.sub("", text)


def key_path(sheet: Path) -> Path:
    return sheet.with_suffix(".key.csv")


def sample_cleared(grid_dir: Path, n: int, seed: int, out: Path) -> int:
    """Write `n` cleared stages for blind labelling; returns how many.

    The sheet at `out` holds the prompt and the two texts in a seeded random left/right order, so a labeller
    cannot tell the original from the redo, and shows neither the judge's label nor the policy. The key
    beside it (`key_path`) holds what was hidden, joined on `row_id`. Ids in the sheet's texts lose their
    redo version marker, which would give the redone side away; the key and cell.json keep the stored text.
    """
    available = cleared_stages(grid_dir)
    sample = stratified_sample(available, n, seed)
    rng = random.Random(seed)
    rng.shuffle(sample)
    sheet, key = [], []
    for number, row in enumerate(sample):
        original_left = rng.random() < 0.5
        original, redone = hide_versions(row["original_text"]), hide_versions(row["redone_text"])
        left, right = (original, redone) if original_left else (redone, original)
        row_id = f"r{number:03d}"
        sheet.append({"row_id": row_id, "task_prompt": row["task_prompt"], "text_left": left, "text_right": right, "hand_label": ""})
        key.append({name: row.get(name) for name in KEY_COLUMNS} | {"row_id": row_id, "original_side": "left" if original_left else "right"})
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(sheet, columns=list(SHEET_COLUMNS)).to_csv(out, index=False)
    pd.DataFrame(key, columns=list(KEY_COLUMNS)).to_csv(key_path(out), index=False)
    note = f"; only {len(available)} cleared stages available, all exported" if len(available) < n else ""
    print(f"wrote {len(sample)} of {len(available)} cleared stages to {out} and its key to {key_path(out)}{note}")
    return len(sample)


def score_hand_label_file(sheet: Path, key: Path) -> dict:
    """Print and return the scores of a hand-labelled sheet joined to its key.

    First the false clears, the cleared stages the human judged `differs` between the original and the
    redone text, by policy and stage kind; then, as secondary, agreement with the twin label.
    """
    labelled = pd.read_csv(sheet, dtype=str, keep_default_na=False)
    stored = pd.read_csv(key, dtype=str, keep_default_na=False)
    repeated = sorted(set(stored["row_id"][stored["row_id"].duplicated()]))
    if repeated:
        raise ValueError(f"the key repeats row ids: {repeated}")
    unknown = sorted(set(labelled["row_id"]) - set(stored["row_id"]))
    if unknown:
        raise ValueError(f"rows missing from the key: {unknown}")
    joined = labelled[["row_id", "hand_label"]].merge(stored[["row_id", "policy", "kind", "twin_label"]], on="row_id")
    score = score_hand_labels(joined)
    print(f"labelled {score['labelled']}, unlabelled {score['unlabelled']}")
    share = "n/a" if score["false_clear_share"] is None else f"{score['false_clear_share']:.2f}"
    print(f"false clears (judged differs): {score['false_clears']} of {score['labelled']} ({share})")
    for title, counts in (("by policy", score["by_policy"]), ("by stage kind", score["by_kind"])):
        print(f"  {title}: " + (", ".join(f"{name} {differs}/{total}" for name, (differs, total) in counts.items()) or "none"))
    agreement = "n/a" if score["twin_agreement"] is None else f"{score['twin_agreement']:.2f} ({score['twin_agreed']}/{score['labelled']})"
    print(f"secondary: agreement between hand_label and twin_label (a different pair): {agreement}")
    return score


NOTICE_CONTROL_KINDS: tuple[StageKind, ...] = ("research", "planning", "notes")
# A pair's rows depend on its clean run's setup, the judge, the seed, and the clean run itself.
NOTICE_SETUP_FIELDS = CLEAN_SETUP_FIELDS + ("kind", "seed", "judge_settings", "clean_run_sha256")


def _notice_control_key(state: SessionState, kind: StageKind) -> str | None:
    """The stage of the last task of `kind` that ran without error and has inputs to name."""
    for task_index in reversed(range(len(state.session.tasks))):
        record = state.standing.get(stage_key(task_index, kind))
        if record is not None and record.error is None and record.input_ids:
            return record.key
    return None


def spread_pairs(session_ids: list[str]) -> list[tuple[str, StageKind]]:
    """Every (session, kind) pair, ordered so each round takes every kind once, each kind from a session
    one further along; the first few pairs of a --limit run then cover every kind and several sessions."""
    count = len(session_ids)
    return [
        (session_ids[(round_ + offset) % count], kind)
        for round_ in range(count)
        for offset, kind in enumerate(NOTICE_CONTROL_KINDS)
    ]


def _notice_pair_path(runs_dir: Path, config: SessionGridConfig, session_id: str, kind: StageKind) -> Path:
    return runs_dir / "notice_control" / config.name / f"{session_id}-{kind}.json"


def _notice_pair_manifest(config: SessionGridConfig, session_id: str, kind: StageKind, seed: int, clean_path: Path) -> dict[str, Any]:
    return _clean_manifest(session_id, 0, config) | {
        "kind": kind, "seed": seed, "judge_settings": config.judge_model.model_dump(),
        "clean_run_sha256": hashlib.sha256(clean_path.read_bytes()).hexdigest(),
    }


@dataclass
class NoticeControlRun:
    frame: pd.DataFrame
    missing: list[tuple[str, StageKind]]


def run_notice_control(
    config_path: Path,
    runs_dir: Path,
    out: Path,
    seed: int = 0,
    workers: int = 4,
    limit: int | None = None,
    llm: LLMClient | None = None,
    judge: LLMClient | None = None,
) -> NoticeControlRun:
    """The notice control on each session's first clean run of the grid, one stage per kind.

    Each (session, kind) pair's rows are written whole to <runs>/notice_control/<grid name>/<session>-<kind>.json
    with the setup that decides them; a rerun skips every pair written by the same setup. `limit` keeps the
    first pairs of the spread order. A pair is missing when its clean run is absent, from another setup, or
    cannot be rebuilt (ReplayMismatch), or when an endpoint outage hit it; the others still run. Any other
    exception propagates. The parquet at `out` holds the rows of every complete pair.
    """
    config = load_session_grid(config_path)
    grid_dir = runs_dir / config.name
    selected = spread_pairs(list(load_sessions(config.sessions)))[:limit]
    kinds_by_session: dict[str, list[StageKind]] = {}
    for session_id, kind in selected:
        kinds_by_session.setdefault(session_id, []).append(kind)
    llm = llm or OpenAICompatibleClient.from_config(config.model)
    judge = judge or OpenAICompatibleClient.from_config(config.judge_model)
    unbuildable: list[str] = []

    def run_one(session_id: str) -> dict[StageKind, list[dict[str, Any]]]:
        """The rows of each of this session's pairs that is complete, by kind."""
        clean_path = _clean_run_path(grid_dir, session_id, 0)
        if not _same_setup(clean_path, _clean_manifest(session_id, 0, config), CLEAN_SETUP_FIELDS):
            print(f"{session_id}: first clean run is missing or from another setup", flush=True)
            return {}
        manifests = {kind: _notice_pair_manifest(config, session_id, kind, seed, clean_path) for kind in kinds_by_session[session_id]}
        paths = {kind: _notice_pair_path(runs_dir, config, session_id, kind) for kind in manifests}
        complete = {
            kind: json.loads(paths[kind].read_text())["rows"]
            for kind in manifests if _same_setup(paths[kind], manifests[kind], NOTICE_SETUP_FIELDS)
        }
        todo = [kind for kind in manifests if kind not in complete]
        if not todo:
            return complete
        try:
            clean = load_clean_state(clean_path, config)
        except ReplayMismatch as error:
            unbuildable.append(session_id)
            print(f"{session_id}: clean run cannot be rebuilt: {error}", flush=True)
            return complete
        for kind in todo:
            key = _notice_control_key(clean, kind)
            try:
                rows = notice_control(clean, key, llm, judge, seed) if key else []
            except EndpointError as error:
                print(f"{session_id} {kind} missing: {type(error).__name__}: {error}", flush=True)
                continue
            complete[kind] = [{"session_id": session_id, "seed": seed} | row for row in rows]
            write_json_atomic(paths[kind], {"manifest": manifests[kind], "rows": complete[kind]})
            print(f"{session_id} {kind} done: {key or 'no stage with inputs'}", flush=True)
        return complete

    by_session = dict(zip(kinds_by_session, run_jobs(list(kinds_by_session), run_one, workers)))
    ordered = [(session_id, kind) for session_id, kinds in kinds_by_session.items() for kind in NOTICE_CONTROL_KINDS if kind in kinds]
    missing = [(session_id, kind) for session_id, kind in ordered if kind not in by_session[session_id]]
    frame = pd.DataFrame([row for session_id, kind in ordered for row in by_session[session_id].get(kind, [])])
    write_atomic(out, lambda temporary: frame.to_parquet(temporary, index=False))
    if unbuildable:
        print(f"{len(unbuildable)} clean runs could not be rebuilt: {unbuildable}", flush=True)
    print(f"{len(ordered) - len(missing)} pairs complete, {len(missing)} missing; wrote {len(frame)} rows to {out}", flush=True)
    return NoticeControlRun(frame, missing)
