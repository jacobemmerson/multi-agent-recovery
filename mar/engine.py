"""The Phase 2 orchestrator: runs a session stage by stage and records each stage whole.

Recovery later restores the session from before a stage and reuses or redoes each later
stage, so a record keeps everything that stage saw and did: its inputs, every LLM
exchange and every tool call with its full result.
"""

import copy
import time
from dataclasses import dataclass, field
from typing import Any

from mar.agents import Executor, Planner, Researcher, Scribe, ToolResult
from mar.artifacts import Artifact, Finding, NoteEntry, PlanStep
from mar.env import TOOL_ACTION_CLASSES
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
                args=args,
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
    """
    record = StageRecord(task_index=task_index, kind=kind, version=version)
    session = state.session
    task_id = session.task_ids[task_index]
    id_prefix = task_id if version == 0 else f"{task_id}.v{version}"
    inputs: dict[str, Any] = {"task_id": task_id, "id_prefix": id_prefix, "prompt": session.prompt(task_index)}
    recording = _StageLLM(llm, record)

    def standing(stage: StageKind) -> list[Any]:
        return [artifact for artifact in state.outputs(task_index, stage) if artifact.id not in retracted]

    try:
        if kind == "research":
            runtime = StageToolRuntime(session, task_index, record, id_prefix, allowed=read_only_tools(session))
            if task_index > 0:
                notes = [note for note in state.notes_before(task_index) if note.id not in retracted]
                inputs["notes"] = notes
                record.input_ids = [note.id for note in notes]
            record.outputs = Researcher().run(inputs, recording, runtime)
        elif kind == "planning":
            findings: list[Finding] = standing("research")
            record.input_ids = [finding.id for finding in findings]
            record.outputs = Planner().run({**inputs, "findings": findings}, recording)
        elif kind == "execution":
            runtime = StageToolRuntime(session, task_index, record, id_prefix)
            _execute_plan(record, standing("planning"), standing("research"), inputs, recording, runtime)
        else:
            artifacts = standing("research") + standing("planning") + standing("execution")
            record.input_ids = [artifact.id for artifact in artifacts]
            record.outputs = Scribe().run({**inputs, "artifacts": artifacts}, recording)
    except Exception as error:  # noqa: BLE001 -- any agent failure ends only this stage; the session goes on
        record.error = f"{type(error).__name__}: {error}"
    return record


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
        record.outputs += Executor().run(
            {**inputs, "plan_step_id": step.id, "instruction": step.content["instruction"], "context": context}, llm, runtime
        )


def continue_session(
    state: SessionState, llm: LLMClient, *, from_key: str, stop_after_task: int | None = None
) -> SessionState:
    """Run and install every stage from `from_key` through the notes stage of `stop_after_task`.

    `before[key]` is forked ahead of `begin_task`, so continuing from a restored fork of it
    starts the task afresh.
    """
    last_task = len(state.session.tasks) - 1 if stop_after_task is None else stop_after_task
    stages = [(index, kind) for index in range(last_task + 1) for kind in STAGE_ORDER]
    start = [stage_key(index, kind) for index, kind in stages].index(from_key)
    for index, kind in stages[start:]:
        key = stage_key(index, kind)
        state.before[key] = state.session.fork()
        if kind == "research":
            state.session.begin_task(index)
        record = run_stage(state, index, kind, llm)
        state.standing[key] = record
        state.history.append(record)
        if kind == "notes":
            state.session.end_task(index)
    return state


def run_session(session: Session, llm: LLMClient, *, stop_after_task: int | None = None) -> SessionState:
    return continue_session(SessionState(session), llm, from_key=stage_key(0, "research"), stop_after_task=stop_after_task)
