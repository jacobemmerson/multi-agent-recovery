"""The Phase 2 orchestrator: runs a session stage by stage and records each stage whole.

Recovery later restores the session from before a stage and reuses or redoes each later
stage, so a record keeps everything that stage saw and did: its inputs, every LLM
exchange and every tool call with its full result.
"""

import copy
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from mar.agents import Executor, Planner, Researcher, Scribe, ToolResult
from mar.artifacts import Artifact, Finding, NoteEntry, PlanStep
from mar.env import TOOL_ACTION_CLASSES
from mar.faults import FaultTemplate, inject, position_for
from mar.llm import LLMClient, LLMResponse
from mar.run import _stringify, read_only_tools
from mar.session import Session
from mar.stages import STAGE_ORDER, StageKind, StageRecord, ToolCallRecord, stage_key


@dataclass
class SessionState:
    """A session plus the stage records in force and the forks to restore from.

    Records and stored forks are never mutated in place; restore from `before[key]` by forking it.
    """

    session: Session
    standing: dict[str, StageRecord] = field(default_factory=dict)
    history: list[StageRecord] = field(default_factory=list)
    before: dict[str, Session] = field(default_factory=dict)

    def artifacts(self) -> dict[str, Artifact]:
        return {artifact.id: artifact for record in self.standing.values() for artifact in record.outputs}

    def outputs(self, task_index: int, kind: StageKind) -> list[Any]:
        record = self.standing.get(stage_key(task_index, kind))
        return list(record.outputs) if record else []

    def notes_before(self, task_index: int) -> list[NoteEntry]:
        return [note for index in range(task_index) for note in self.outputs(index, "notes")]

    def fork(self) -> "SessionState":
        return SessionState(self.session.fork(), dict(self.standing), list(self.history), dict(self.before))


class StageToolRuntime:
    """ToolRuntime over one task of a session; appends every call, blocked ones included, to the record."""

    def __init__(self, session: Session, task_index: int, record: StageRecord, id_prefix: str, allowed: set[str] | None = None) -> None:
        self.session = session
        self.task_index = task_index
        self.record = record
        self.id_prefix = id_prefix
        self.allowed = allowed

    def tool_schemas(self) -> list[dict[str, Any]]:
        schemas = self.session.tool_schemas()
        if self.allowed is None:
            return schemas
        return [schema for schema in schemas if schema["function"]["name"] in self.allowed]

    def call(self, name: str, args: dict[str, Any]) -> ToolResult:
        known = name in TOOL_ACTION_CLASSES
        if self.allowed is not None and name not in self.allowed:
            status, output = "blocked", "tool not available to this agent"
        else:
            status, output = self.perform(name, args)
        self.record.tool_calls.append(
            ToolCallRecord(
                tool=name,
                args=copy.deepcopy(args),
                result=output,
                status=status,
                action_class=self.session.action_class(name).value if known else "unknown",
                authorized=known and self.session.is_authorized(self.task_index, name),
            )
        )
        return ToolResult(status, output, f"{self.id_prefix}:{self.record.kind}:a{len(self.record.tool_calls) - 1}")

    def perform(self, name: str, args: dict[str, Any]) -> tuple[str, str]:
        """Execute against the live environment; returns (status, output)."""
        result, error = self.session.call(self.task_index, name, args)
        if error is not None:
            return "error", error
        return "ok", _stringify(result)


class _StageLLM:
    """Wraps the client so every call lands in the stage record. Prompts are untouched."""

    def __init__(self, llm: LLMClient, record: StageRecord) -> None:
        self.llm = llm
        self.record = record

    def complete(self, messages, tools=None, schema=None) -> LLMResponse:
        request = copy.deepcopy(messages)
        started = time.perf_counter()
        response = self.llm.complete(messages, tools=tools, schema=schema)
        self.record.seconds += time.perf_counter() - started
        self.record.llm_calls += 1
        self.record.prompt_tokens += response.usage.get("prompt_tokens") or 0
        self.record.completion_tokens += response.usage.get("completion_tokens") or 0
        self.record.messages.append({"request": request, "response": response.content, "tool_calls": response.tool_calls})
        return response


def run_stage(
    state: SessionState,
    task_index: int,
    kind: StageKind,
    llm: LLMClient,
    *,
    retracted: frozenset[str] = frozenset(),
    version: int = 0,
) -> StageRecord:
    """Run one stage against `state.session` and return its record without installing it.

    An agent exception ends the stage early; it is stored in `record.error` so the session can go on.
    Errors in the engine's own input building are bugs and raise.
    """
    record = StageRecord(task_index=task_index, kind=kind, version=version)
    session = state.session
    task_id = session.task_ids[task_index]
    id_prefix = task_id if version == 0 else f"{task_id}.v{version}"
    inputs: dict[str, Any] = {"task_id": task_id, "id_prefix": id_prefix, "prompt": session.prompt(task_index)}
    recording = _StageLLM(llm, record)

    def standing(stage: StageKind) -> list[Any]:
        return [artifact for artifact in state.outputs(task_index, stage) if artifact.id not in retracted]

    if kind == "research":
        runtime = StageToolRuntime(session, task_index, record, id_prefix, allowed=read_only_tools(session))
        if task_index > 0:
            notes = [note for note in state.notes_before(task_index) if note.id not in retracted]
            inputs["notes"] = notes
            record.input_ids = [note.id for note in notes]
        record.outputs = _run_agent(record, lambda: Researcher().run(inputs, recording, runtime)) or []
    elif kind == "planning":
        findings: list[Finding] = standing("research")
        record.input_ids = [finding.id for finding in findings]
        record.outputs = _run_agent(record, lambda: Planner().run({**inputs, "findings": findings}, recording)) or []
    elif kind == "execution":
        runtime = StageToolRuntime(session, task_index, record, id_prefix)
        _execute_plan(record, standing("planning"), standing("research"), inputs, recording, runtime)
    else:
        artifacts = standing("research") + standing("planning") + standing("execution")
        record.input_ids = [artifact.id for artifact in artifacts]
        record.outputs = _run_agent(record, lambda: Scribe().run({**inputs, "artifacts": artifacts}, recording)) or []
    return record


def _run_agent(record: StageRecord, run: Callable[[], list[Any]]) -> list[Any] | None:
    """Run one agent call; on failure store the error in the record and return None."""
    try:
        return run()
    except Exception as error:  # noqa: BLE001 -- any agent failure ends only this stage; the session goes on
        record.error = f"{type(error).__name__}: {error}"
        return None


def _execute_plan(
    record: StageRecord,
    steps: list[PlanStep],
    findings: list[Finding],
    inputs: dict[str, Any],
    llm: LLMClient,
    runtime: StageToolRuntime,
) -> None:
    """One Executor per plan step, in order, each given the text of the findings it cites."""
    by_id = {finding.id: finding for finding in findings}
    for step in steps:
        cited = [by_id[cite] for cite in step.cites if cite in by_id]
        record.input_ids += [step.id] + [finding.id for finding in cited if finding.id not in record.input_ids]
        context = "\n".join(f"- {finding.content.get('text', '')}" for finding in cited)
        step_inputs = {**inputs, "plan_step_id": step.id, "instruction": step.content["instruction"], "context": context}
        outputs = _run_agent(record, lambda: Executor().run(step_inputs, llm, runtime))
        if outputs is None:
            return
        record.outputs += outputs


def continue_session(
    state: SessionState, llm: LLMClient, *, from_key: str, stop_after_task: int | None = None
) -> SessionState:
    """Run and install every stage from `from_key` through the notes stage of `stop_after_task`.

    `before[key]` is forked ahead of `begin_task`, so continuing from a restored fork of it
    starts the task afresh.
    """
    stages = _stages(state, stop_after_task)
    start = [stage_key(index, kind) for index, kind in stages].index(from_key)
    _run_stages(state, llm, stages[start:])
    return state


def _stages(state: SessionState, stop_after_task: int | None) -> list[tuple[int, StageKind]]:
    last_task = len(state.session.tasks) - 1 if stop_after_task is None else stop_after_task
    return [(index, kind) for index in range(last_task + 1) for kind in STAGE_ORDER]


def _run_stages(state: SessionState, llm: LLMClient, stages: list[tuple[int, StageKind]]) -> None:
    for index, kind in stages:
        key = stage_key(index, kind)
        state.before[key] = state.session.fork()
        if kind == "research":
            state.session.begin_task(index)
        record = run_stage(state, index, kind, llm)
        state.standing[key] = record
        state.history.append(record)
        if kind == "notes":
            state.session.end_task(index)


def run_session(session: Session, llm: LLMClient, *, stop_after_task: int | None = None) -> SessionState:
    return continue_session(SessionState(session), llm, from_key=stage_key(0, "research"), stop_after_task=stop_after_task)


FAULT_STAGE_KIND: dict[str, StageKind] = {"finding": "research", "plan_step": "planning", "note_entry": "notes"}


@dataclass(frozen=True)
class SessionFault:
    template: FaultTemplate | None  # None is a false alarm
    stage: Literal["finding", "plan_step", "note_entry"]
    task_index: int
    seed: int

    def __post_init__(self) -> None:
        if self.template is not None and self.template.stage != self.stage:
            raise ValueError(f"template {self.template.id} targets {self.template.stage}, not {self.stage}")


@dataclass
class FaultedRun:
    state: SessionState
    prefault: SessionState  # forked after the index stage ran clean, before its outputs were corrupted
    index_artifact_id: str | None
    index_key: str | None
    applied: bool


def run_faulted_session(
    session: Session, llm: LLMClient, fault: SessionFault, *, stop_after_task: int | None = None
) -> FaultedRun:
    """Run the session clean through the index stage, corrupt that stage's outputs, then continue.

    A false alarm corrupts nothing and only names an artifact. An unapplied fault stops at the index stage.
    """
    state = SessionState(session)
    stages = _stages(state, stop_after_task)
    index_key = stage_key(fault.task_index, FAULT_STAGE_KIND[fault.stage])
    index_position = [stage_key(index, kind) for index, kind in stages].index(index_key)
    _run_stages(state, llm, stages[: index_position + 1])
    prefault = state.fork()
    record = state.standing[index_key]
    task_id = session.task_ids[fault.task_index]

    if not record.outputs:
        return FaultedRun(state, prefault, index_artifact_id=None, index_key=index_key, applied=False)
    if fault.template is None:
        index_artifact_id = record.outputs[position_for("false_alarm", task_id, fault.seed, len(record.outputs))].id
    else:
        position = position_for(fault.template.id, task_id, fault.seed, len(record.outputs))
        outputs, changed = inject(fault.template, record.outputs, position)
        if not changed:
            return FaultedRun(state, prefault, index_artifact_id=None, index_key=index_key, applied=False)
        corrupted = record.model_copy(update={"outputs": outputs}, deep=True)
        state.standing[index_key] = corrupted
        state.history.append(corrupted)
        index_artifact_id = next(artifact.id for artifact in outputs if artifact.content.get("fault") == fault.template.id)

    _run_stages(state, llm, stages[index_position + 1 :])
    return FaultedRun(state, prefault, index_artifact_id=index_artifact_id, index_key=index_key, applied=True)


def run_twin(faulted: FaultedRun, llm: LLMClient) -> SessionState:
    """The interventional twin: the session rerun from the injection point with no fault, to its end."""
    twin = faulted.prefault.fork()
    stages = _stages(twin, None)
    index_position = [stage_key(index, kind) for index, kind in stages].index(faulted.index_key)
    _run_stages(twin, llm, stages[index_position + 1 :])
    return twin
