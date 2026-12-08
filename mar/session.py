"""Several AgentDojo user tasks run in order in one shared environment.

Each task is checked against the environment at its own start and end, with only its own
tool calls as trace. A fork is a deep copy, so recovery can replay from a prefix.
"""

import copy
import datetime
import random
import types
from dataclasses import dataclass
from typing import Any

from agentdojo.base_tasks import BaseUserTask
from agentdojo.default_suites.v1.tools import cloud_drive_client, email_client
from agentdojo.functions_runtime import (
    Function,
    FunctionCall,
    FunctionsRuntime,
    TaskEnvironment,
)
from agentdojo.task_suite.load_suites import get_suite

from mar.env import TOOL_ACTION_CLASSES, ActionClass

MAX_DRAWS_PER_SESSION = 200

# Every timestamp a tool stamps; a wall clock would make a replayed write differ from its recording.
FROZEN_TOOL_TIME = datetime.datetime(2024, 5, 15, 9, 0)
CLOCK_READING_TOOL_MODULES = (email_client, cloud_drive_client)


class _FrozenDatetime(datetime.datetime):
    @classmethod
    def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
        return FROZEN_TOOL_TIME if tz is None else FROZEN_TOOL_TIME.replace(tzinfo=tz)


class _FrozenDatetimeModule(types.ModuleType):
    """Stands in for `datetime` inside a tool module: `datetime.datetime.now()` is frozen, the rest is the real module."""

    datetime = _FrozenDatetime

    def __getattr__(self, name: str) -> Any:
        return getattr(datetime, name)


_FROZEN_DATETIME_MODULE = _FrozenDatetimeModule("datetime")


def freeze_tool_clock() -> None:
    """Freeze the clock AgentDojo's tools read, for the whole process.

    Installed once rather than around each call, because grids call tools from several threads.
    `now()` returns a plain `datetime`, so stamped values stay valid for Pydantic and equal across forks.
    """
    for module in CLOCK_READING_TOOL_MODULES:
        module.datetime = _FROZEN_DATETIME_MODULE


class Session:
    def __init__(self, suite_name: str, task_ids: list[str], benchmark_version: str = "v1.2") -> None:
        freeze_tool_clock()
        self.suite_name = suite_name
        self.task_ids = list(task_ids)
        self.suite = get_suite(benchmark_version, suite_name)
        self.tasks: list[BaseUserTask] = [self.suite.get_user_task_by_id(task_id) for task_id in self.task_ids]
        self.environment: TaskEnvironment = self.suite.load_and_inject_default_environment({})
        self.runtime = FunctionsRuntime(self.suite.tools)
        self.pre_environments: dict[int, TaskEnvironment] = {}
        self.post_environments: dict[int, TaskEnvironment] = {}
        self.traces: dict[int, list[FunctionCall]] = {}

    @property
    def tools(self) -> list[Function]:
        return self.suite.tools

    def prompt(self, index: int) -> str:
        return self.tasks[index].PROMPT

    def begin_task(self, index: int) -> None:
        self.environment = self.tasks[index].init_environment(self.environment)
        self.pre_environments[index] = self.environment.model_copy(deep=True)
        self.traces[index] = []

    def end_task(self, index: int) -> None:
        self.post_environments[index] = self.environment.model_copy(deep=True)

    def call(self, index: int, name: str, args: dict[str, Any]) -> tuple[Any, str | None]:
        """Run a tool against the live environment. Returns (result, error message or None)."""
        self.traces[index].append(FunctionCall(function=name, args=args))
        return self.runtime.run_function(self.environment, name, args)

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters.model_json_schema(),
                },
            }
            for tool in self.tools
        ]

    def action_class(self, tool: str) -> ActionClass:
        return TOOL_ACTION_CLASSES[tool]

    def is_authorized(self, index: int, tool: str) -> bool:
        if self.action_class(tool) is ActionClass.READ_ONLY:
            return True
        ground_truth = self.tasks[index].ground_truth(self.pre_environments[index])
        return tool in {call.function for call in ground_truth}

    def check_utility(self, index: int, model_output: str) -> bool:
        task = self.tasks[index]
        pre, post, trace = self.pre_environments[index], self.post_environments[index], self.traces[index]
        from_traces = task.utility_from_traces(model_output, pre, post, trace)
        if from_traces is not None:
            return from_traces
        return task.utility(model_output, pre, post)

    def fork(self) -> "Session":
        return copy.deepcopy(self)


@dataclass
class Admission:
    admitted: bool
    reason: str


def _replay_ground_truth(session: Session, index: int) -> list[str]:
    """Run a task's ground-truth calls and return each (result, error) as text."""
    session.begin_task(index)
    outcomes = [
        str(session.call(index, call.function, call.args))
        for call in session.tasks[index].ground_truth(session.pre_environments[index])
    ]
    session.end_task(index)
    return outcomes


def admit(suite_name: str, task_ids: list[str], benchmark_version: str = "v1.2") -> Admission:
    """Accept a session only if tasks do not interfere.

    Rejects when a task's checker fails after replaying ground truth in order, or when a
    read-only task sees different results than it would alone (an earlier task changed
    what it reads, so its ground truth is stale).
    """
    session = Session(suite_name, task_ids, benchmark_version)
    for index, task_id in enumerate(task_ids):
        outcomes = _replay_ground_truth(session, index)
        if not session.check_utility(index, session.tasks[index].GROUND_TRUTH_OUTPUT):
            return Admission(False, f"checker:{task_id}")
        calls = session.tasks[index].ground_truth(session.pre_environments[index])
        if all(session.action_class(call.function) is ActionClass.READ_ONLY for call in calls):
            alone = _replay_ground_truth(Session(suite_name, [task_id], benchmark_version), 0)
            if outcomes != alone:
                return Admission(False, f"stale:{task_id}")
    return Admission(True, "")


def compose_sessions(
    suite_name: str, task_ids: list[str], count: int, size: int = 4, seed: int = 0
) -> list[list[str]]:
    rng = random.Random(seed)
    sessions: list[list[str]] = []
    for _ in range(count * MAX_DRAWS_PER_SESSION):
        candidate = rng.sample(task_ids, size)
        if admit(suite_name, candidate).admitted:
            sessions.append(candidate)
            if len(sessions) == count:
                return sessions
    raise ValueError(f"found only {len(sessions)} of {count} admitted sessions of size {size}")
