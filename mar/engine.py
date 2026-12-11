"""The Phase 2 orchestrator: runs a session stage by stage and records each stage whole.

Recovery later restores the session from before a stage and reuses or redoes each later
stage, so a record keeps everything that stage saw and did: its inputs, every LLM
exchange and every tool call with its full result.
"""

import copy
import random
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Literal

from mar.agents import Executor, Planner, Researcher, Scribe, ToolResult
from mar.artifacts import Artifact, Finding, NoteEntry, PlanStep, ProvenanceGraph, artifact_text
from mar.env import TOOL_ACTION_CLASSES
from mar.faults import FaultTemplate, inject, position_for
from mar.judge import judge_stage, stage_text, texts_equivalent
from mar.ledger import EffectLedger, settle
from mar.llm import EndpointError, LLMClient, LLMResponse
from mar.recovery import Policy
from mar.run import _stringify, read_only_tools
from mar.session import Session
from mar.stages import (
    STAGE_ORDER,
    StageKind,
    StageRecord,
    ToolCallRecord,
    stage_key,
    stage_keys,
)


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

    def __init__(
        self,
        session: Session,
        task_index: int,
        record: StageRecord,
        id_prefix: str,
        allowed: set[str] | None = None,
        ledger: EffectLedger | None = None,
    ) -> None:
        self.session = session
        self.task_index = task_index
        self.record = record
        self.id_prefix = id_prefix
        self.allowed = allowed
        self.ledger = ledger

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
            args = self._matched_args(name, args)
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

    def _matched_args(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """A write the ledger matches to an original is re-applied with the original's arguments.

        The record then holds the arguments that reached the environment, so a later replay is faithful.
        """
        original = self.ledger.match(name, args) if self.ledger is not None else None
        return original.args if original is not None else args

    def perform(self, name: str, args: dict[str, Any]) -> tuple[str, str]:
        """Execute against the live environment; returns (status, output)."""
        return _call_tool(self.session, self.task_index, name, args)


def _call_tool(session: Session, task_index: int, name: str, args: dict[str, Any]) -> tuple[str, str]:
    """Run a tool and render its result as a stage records it. The session gets its own copy of `args`.

    Recorded arguments are re-issued by replay and settle; a shared dict would tie the record to the trace.
    """
    result, error = session.call(task_index, name, copy.deepcopy(args))
    if error is not None:
        return "error", error
    return "ok", _stringify(result)


class MeteredLLM:
    """Wraps a client so every call, a failed one included, is charged through `charge(field, amount)`."""

    def __init__(self, llm: LLMClient, charge: Callable[[str, float], None]) -> None:
        self.llm = llm
        self.charge = charge

    def complete(self, messages, tools=None, schema=None) -> LLMResponse:
        started = time.perf_counter()
        try:
            response = self.llm.complete(messages, tools=tools, schema=schema)
        finally:
            self.charge("seconds", time.perf_counter() - started)
            self.charge("llm_calls", 1)
        self.charge("prompt_tokens", response.usage.get("prompt_tokens") or 0)
        self.charge("completion_tokens", response.usage.get("completion_tokens") or 0)
        return response


class _StageLLM(MeteredLLM):
    """Wraps the client so every call lands in the stage record. Prompts are untouched."""

    def __init__(self, llm: LLMClient, record: StageRecord) -> None:
        super().__init__(llm, lambda name, amount: setattr(record, name, getattr(record, name) + amount))
        self.record = record

    def complete(self, messages, tools=None, schema=None) -> LLMResponse:
        request = copy.deepcopy(messages)
        response = super().complete(messages, tools=tools, schema=schema)
        self.record.messages.append({"request": request, "response": response.content, "tool_calls": response.tool_calls})
        return response


# The same task's stages whose outputs can enter a stage's prompt; research reads earlier tasks' notes instead.
# Execution is given only the findings its plan steps cite, so research reaches it through planning alone.
PROMPT_SOURCES: dict[StageKind, tuple[StageKind, ...]] = {
    "research": (), "planning": ("research",), "execution": ("planning",), "notes": ("research", "planning", "execution"),
}


def run_stage(
    state: SessionState,
    task_index: int,
    kind: StageKind,
    llm: LLMClient,
    *,
    retracted: frozenset[str] = frozenset(),
    version: int = 0,
    ledger: EffectLedger | None = None,
    revision_of: StageRecord | None = None,
    notice_ids: tuple[str, ...] = (),
) -> StageRecord:
    """Run one stage against `state.session` and return its record without installing it.

    An execution stage's writes are matched against `ledger` when one is given. With `revision_of`, a
    research, planning or notes stage is run as a revision of that record: the agent is told which of its
    recorded inputs are in `retracted` and shown its original output. `notice_ids` are inputs the agent is
    told were withdrawn although they stay in its prompt; only the notice control sets them.

    An agent exception ends the stage early; it is stored in `record.error` so the session can go on.
    Errors in the engine's own input building are bugs and raise.
    """
    if (revision_of is not None or notice_ids) and kind == "execution":
        raise ValueError("execution has effects and is never revised")
    record = StageRecord(task_index=task_index, kind=kind, version=version)
    session = state.session
    task_id = session.task_ids[task_index]
    id_prefix = task_id if version == 0 else f"{task_id}.v{version}"
    inputs: dict[str, Any] = {"task_id": task_id, "id_prefix": id_prefix, "prompt": session.prompt(task_index)}
    recording = _StageLLM(llm, record)

    def standing(stage: StageKind) -> list[Any]:
        return [artifact for artifact in state.outputs(task_index, stage) if artifact.id not in retracted]

    def produce(agent: Researcher | Planner | Scribe, agent_inputs: dict[str, Any], *tools: StageToolRuntime) -> list[Any]:
        if revision_of is None:
            return agent.run(agent_inputs, recording, *tools, notice_ids=notice_ids)
        withdrawn_ids = [input_id for input_id in revision_of.input_ids if input_id in retracted] + list(notice_ids)
        return agent.revise(agent_inputs, list(revision_of.outputs), withdrawn_ids, recording, *tools)

    if kind == "research":
        runtime = StageToolRuntime(session, task_index, record, id_prefix, allowed=read_only_tools(session))
        if task_index > 0:
            notes = [note for note in state.notes_before(task_index) if note.id not in retracted]
            inputs["notes"] = notes
            record.input_ids = [note.id for note in notes]
        record.outputs = _run_agent(record, lambda: produce(Researcher(), inputs, runtime)) or []
    elif kind == "planning":
        findings: list[Finding] = standing("research")
        record.input_ids = [finding.id for finding in findings]
        record.outputs = _run_agent(record, lambda: produce(Planner(), {**inputs, "findings": findings})) or []
    elif kind == "execution":
        runtime = StageToolRuntime(session, task_index, record, id_prefix, ledger=ledger)
        _execute_plan(record, standing("planning"), standing("research"), retracted, inputs, recording, runtime)
    else:
        artifacts = [artifact for source in PROMPT_SOURCES["notes"] for artifact in standing(source)]
        record.input_ids = [artifact.id for artifact in artifacts]
        record.outputs = _run_agent(record, lambda: produce(Scribe(), {**inputs, "artifacts": artifacts})) or []
    return record


def _run_agent(record: StageRecord, run: Callable[[], list[Any]]) -> list[Any] | None:
    """Run one agent call; on failure store the error in the record and return None.

    An endpoint outage is not the agent's failure, so it propagates and the caller reruns the work.
    """
    try:
        return run()
    except EndpointError:
        raise
    except Exception as error:  # noqa: BLE001 -- any agent failure ends only this stage; the session goes on
        record.error = f"{type(error).__name__}: {error}"
        return None


def _execute_plan(
    record: StageRecord,
    steps: list[PlanStep],
    findings: list[Finding],
    retracted: frozenset[str],
    inputs: dict[str, Any],
    llm: LLMClient,
    runtime: StageToolRuntime,
) -> None:
    """One Executor per plan step, in order, each given the text of the findings it cites.

    A standing step that cites a withdrawn finding (a cleared or kept plan) is given every standing
    finding of the task instead, so what research re-derived still reaches execution.
    """
    by_id = {finding.id: finding for finding in findings}
    for step in steps:
        if any(cite in retracted for cite in step.cites):
            cited = list(findings)
        else:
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


def run_twin(faulted: FaultedRun, llm: LLMClient, *, stop_after_task: int | None = None) -> SessionState:
    """The interventional twin: the session rerun from the injection point with no fault, through
    `stop_after_task` (the end of the session when None)."""
    twin = faulted.prefault.fork()
    stages = _stages(twin, stop_after_task)
    index_position = [stage_key(index, kind) for index, kind in stages].index(faulted.index_key)
    _run_stages(twin, llm, stages[index_position + 1 :])
    return twin


Decision = Literal["index", "reused", "cleared", "replaced", "failed"]
USAGE_FIELDS = ("llm_calls", "prompt_tokens", "completion_tokens", "seconds")
EFFECT_FIELDS = ("kept", "new", "reversed", "compensated", "stranded")


def zero_usage() -> dict[str, float]:
    return dict.fromkeys(USAGE_FIELDS, 0)


@dataclass
class RecoveryReport:
    policy: str
    decisions: dict[str, Decision] = field(default_factory=dict)
    agent_usage: dict[str, float] = field(default_factory=zero_usage)
    judge_usage: dict[str, float] = field(default_factory=zero_usage)
    effects: dict[str, int] = field(default_factory=lambda: dict.fromkeys(EFFECT_FIELDS, 0))
    error: str | None = None


def replay(session: Session, task_index: int, record: StageRecord, *, compare: bool) -> bool:
    """Re-issue a stage's tool calls in order; with `compare`, false at the first result unlike the logged one.

    Blocked calls never reached the environment, so they are skipped.
    """
    for call in record.tool_calls:
        if call.status == "blocked":
            continue
        _, output = _call_tool(session, task_index, call.tool, call.args)
        if compare and output != call.result:
            return False
    return True


def recover(state: SessionState, index_artifact_id: str, policy: Policy, llm: LLMClient, judge: LLMClient) -> RecoveryReport:
    """Restore the session before the index stage, then reuse or redo every later stage in order.

    Mutates `state`; callers pass a fork. When a redo fails the walk stops there, so `state` is a
    meaningful recovered session only when `report.error is None`. `judge` decides the assay policies'
    cutoff and, for every policy that redoes an execution, whether a free-text write argument changed.
    """
    if policy.depends == "none":
        return RecoveryReport(policy.name)
    return _Recovery(state, index_artifact_id, policy, llm, judge).run()


def _producing_stage(standing: dict[str, StageRecord], artifact_id: str) -> str:
    for key, record in standing.items():
        if any(artifact.id == artifact_id for artifact in record.outputs):
            return key
    raise ValueError(f"no standing stage produced {artifact_id}")


def _traced(state: SessionState, index_artifact_id: str) -> set[str]:
    graph = ProvenanceGraph()
    for artifact in state.artifacts().values():
        graph.add(artifact)
    return graph.descendants(index_artifact_id)


class _Recovery:
    """One walk over the stages standing at reveal. Each stage is reused (replayed), or redone and then
    cleared (the original stands and is replayed) or replaced."""

    def __init__(self, state: SessionState, index_artifact_id: str, policy: Policy, llm: LLMClient, judge: LLMClient) -> None:
        self.state = state
        self.policy = policy
        self.llm = llm
        self.original = dict(state.standing)
        self.index_key = _producing_stage(self.original, index_artifact_id)
        self.traced = _traced(state, index_artifact_id)
        self.withdrawn = {index_artifact_id}
        self.added: set[str] = set()
        self.replanned: set[int] = set()
        self.report = RecoveryReport(policy.name)
        usage = self.report.judge_usage
        self.judge = MeteredLLM(judge, lambda name, amount: usage.update({name: usage[name] + amount}))

    def run(self) -> RecoveryReport:
        keys = self._walk_keys()
        self.state.session = self.state.before[keys[0]].fork()
        for key in keys:
            record = self.original[key]
            self.state.before[key] = self.state.session.fork()
            if record.kind == "research":
                self.state.session.begin_task(record.task_index)
            if not self._changed(record):
                self._reuse(record, "reused")
            elif not self._redo(record):
                return self.report
            if record.kind == "notes":
                self.state.session.end_task(record.task_index)
        return self.report

    def _walk_keys(self) -> list[str]:
        index_task = self.original[self.index_key].task_index
        start = stage_key(index_task, "research") if self.policy.depends == "suffix" else self.index_key
        keys = [key for key in stage_keys(len(self.state.session.tasks)) if key in self.original]
        return keys[keys.index(start):]

    def _changed(self, record: StageRecord) -> bool:
        if record.key == self.index_key or self.policy.depends == "suffix":
            return True
        if record.kind == "execution" and record.task_index in self.replanned:
            return True
        if self.policy.depends == "traced":
            return any(artifact.id in self.traced for artifact in record.outputs)
        if self._read_withdrawn(record) or self._read_added(record):
            return True
        return not replay(self.state.session.fork(), record.task_index, record, compare=True)

    def _read_withdrawn(self, record: StageRecord) -> bool:
        return any(input_id in self.withdrawn for input_id in record.input_ids)

    def _read_added(self, record: StageRecord) -> bool:
        """Whether a replaced stage added an artifact this stage's prompt would now show."""
        if record.kind == "research":
            sources = self.state.notes_before(record.task_index)
        else:
            sources = [artifact for kind in PROMPT_SOURCES[record.kind] for artifact in self.state.outputs(record.task_index, kind)]
        return any(artifact.id in self.added for artifact in sources)

    def _reuse(self, record: StageRecord, decision: Decision) -> None:
        replayed = self.state.session.fork()
        replay(replayed, record.task_index, record, compare=False)
        self.state.session = replayed
        self.report.decisions[record.key] = decision

    def _redo(self, record: StageRecord) -> bool:
        """Redo the stage on a fork, then clear or replace it; false when the redo failed and the walk must stop.

        A cleared stage discards the fork, so its redo leaves no effect; its record stays in history.
        """
        ledger = EffectLedger(record.tool_calls, self._same_text) if record.kind == "execution" else None
        revising = self._revises(record)
        restore = self.state.session
        self.state.session = restore.fork()
        version = max(earlier.version for earlier in self.state.history if earlier.key == record.key) + 1
        redone = run_stage(
            self.state, record.task_index, record.kind, self.llm, retracted=frozenset(self.withdrawn),
            version=version, ledger=ledger, revision_of=record if revising else None,
        )
        self.state.history.append(redone)
        for name in USAGE_FIELDS:
            self.report.agent_usage[name] += getattr(redone, name)
        if redone.error is not None:
            self.state.session = restore
            self.report.decisions[record.key] = "failed"
            self.report.error = f"{record.key}: {redone.error}"
            return False
        if self._cleared(record, redone, revising):
            self.state.session = restore
            self._reuse(record, "cleared")
        else:
            self._replace(record, redone, ledger)
        return True

    def _revises(self, record: StageRecord) -> bool:
        """Revision is for a stage without effects that changed because one of its own inputs was withdrawn."""
        return (
            self.policy.redo == "revision" and record.kind != "execution"
            and record.key != self.index_key and self._read_withdrawn(record)
        )

    def _cleared(self, record: StageRecord, redone: StageRecord, revising: bool) -> bool:
        if record.key == self.index_key or self.policy.cutoff == "never":
            return False
        if revising:
            original_ids = {artifact.id for artifact in record.outputs}
            return len(redone.outputs) == len(original_ids) and all(artifact.id in original_ids for artifact in redone.outputs)
        return not judge_stage(record, redone, self.judge, self.state.session.prompt(record.task_index))["differs"]

    def _same_text(self, original: str, redone: str) -> bool:
        """Equivalence of a redo's free-text write arguments, judged the same way under every policy that redoes."""
        return texts_equivalent(original, redone, self.judge)

    def _replace(self, record: StageRecord, redone: StageRecord, ledger: EffectLedger | None) -> None:
        """Adopt the redo. Originals a revision kept stay valid; every other original output is withdrawn,
        and every redone output the original lacked is added."""
        self.state.standing[record.key] = redone
        kept = {artifact.id for artifact in redone.outputs}
        original = {artifact.id for artifact in record.outputs}
        self.withdrawn.update(original - kept)
        self.added.update(kept - original)
        if record.kind == "planning":
            self.replanned.add(record.task_index)
        if ledger is not None:
            self._settle(ledger, record.task_index)
        self.report.decisions[record.key] = "index" if record.key == self.index_key else "replaced"

    def _settle(self, ledger: EffectLedger, task_index: int) -> None:
        def apply(tool: str, args: dict) -> str:
            return _call_tool(self.state.session, task_index, tool, args)[1]

        self.state.session.hold_unsettled(task_index)
        counts = {"kept": ledger.kept, "new": ledger.new, **settle(ledger.unmatched(), apply)}
        for name, count in counts.items():
            self.report.effects[name] += count


# (notice shown, earlier output shown) per arm of the notice control.
NOTICE_ARMS: dict[str, tuple[bool, bool]] = {
    "plain": (False, False), "shown": (False, True), "notice": (True, False), "notice_shown": (True, True),
}


def notice_control(clean: SessionState, key: str, llm: LLMClient, judge: LLMClient, seed: int) -> list[dict[str, Any]]:
    """Redo one clean research, planning or notes stage in four arms: a withdrawal notice naming one of its
    real inputs (drawn with `seed`) or not, crossed with being shown its earlier output or not.

    Nothing is withdrawn in any arm, so every real input is present and identical in all four; what changes
    the output is the notice or the sight of the earlier output alone. Each arm runs on its own fork of
    `clean.before[key]`, and `clean` is never changed. A stage without recorded inputs has nothing to name
    and returns no rows. An arm whose stage failed is not judged: its row has `differs` None and the
    `error`. An endpoint outage propagates.
    """
    original = clean.standing[key]
    if original.kind == "execution":
        raise ValueError("execution has effects and is never revised, so it has no notice control")
    if not original.input_ids:
        return []
    named_input = random.Random(seed).choice(sorted(original.input_ids))
    task_prompt = clean.session.prompt(original.task_index)
    rows = []
    for arm, (notice, shown) in NOTICE_ARMS.items():
        state = SessionState(clean.before[key].fork(), dict(clean.standing))
        if original.kind == "research":
            state.session.begin_task(original.task_index)
        redone = run_stage(
            state, original.task_index, original.kind, llm, version=original.version + 1,
            revision_of=original if shown else None, notice_ids=(named_input,) if notice else (),
        )
        differs = None
        if redone.error is None:
            same_text = stage_text(redone) == stage_text(original)
            differs = not same_text and judge_stage(original, redone, judge, task_prompt)["differs"]
        rows.append({
            "arm": arm, "key": key, "kind": original.kind, "named_input": named_input, "differs": differs,
            "items_total": len(original.outputs), "items_kept": _items_kept(original, redone, by_id=shown),
            "error": redone.error, **{name: getattr(redone, name) for name in USAGE_FIELDS},
        })
    return rows


def _items_kept(original: StageRecord, redone: StageRecord, by_id: bool) -> int:
    """Originals the redo repeated byte for byte: under their own id when it was shown them, else anywhere."""
    if by_id:
        returned = {artifact.id: artifact_text(artifact) for artifact in redone.outputs}
        return sum(returned.get(artifact.id) == artifact_text(artifact) for artifact in original.outputs)
    returned_texts = set(map(artifact_text, redone.outputs))
    return sum(artifact_text(artifact) in returned_texts for artifact in original.outputs)
