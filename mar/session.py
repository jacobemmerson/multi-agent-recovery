"""Several AgentDojo user tasks run in order in one shared environment.

Each task is checked against the environment at its own start and end, with only its own
tool calls as trace. A fork is a deep copy, so recovery can replay from a prefix.
"""

import copy
import datetime
import json
import random
import threading
import types
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from agentdojo.base_tasks import BaseUserTask
from agentdojo.default_suites.v1.tools import (
    calendar_client,
    cloud_drive_client,
    dynamic_banking_client,
    dynamic_calendar_client,
    dynamic_email_client,
    email_client,
    github_client,
    shopping_client,
)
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
# Each suite's clock reads its own "today" (its calendar's current day), so new emails and payments
# fall on the day the tasks speak of; AgentDyn's is set after shopping's last seeded email.
FROZEN_TOOL_TIME = datetime.datetime(2024, 5, 15, 9, 0)
FROZEN_AGENTDYN_TOOL_TIME = datetime.datetime(2024, 5, 19, 17, 0)
CLOCK_READING_TOOL_MODULES = {
    email_client: FROZEN_TOOL_TIME,
    cloud_drive_client: FROZEN_TOOL_TIME,
    dynamic_email_client: FROZEN_AGENTDYN_TOOL_TIME,
    shopping_client: FROZEN_AGENTDYN_TOOL_TIME,
    github_client: FROZEN_AGENTDYN_TOOL_TIME,
}
# One-time passwords and order ids; see `Session.call` for how each draw is made repeatable.
RANDOM_DRAWING_TOOL_MODULES = (shopping_client, dynamic_banking_client, github_client)
# Event participants are deduplicated with `list(set(...))`, whose order follows the process's hash seed.
SET_ORDERING_TOOL_MODULES = (calendar_client, dynamic_calendar_client)


class _FrozenDatetimeModule(types.ModuleType):
    """Stands in for `datetime` inside a tool module: `datetime.now()` and `date.today()` are frozen, the rest is the real module."""

    def __init__(self, moment: datetime.datetime) -> None:
        super().__init__("datetime")

        class FrozenDatetime(datetime.datetime):
            @classmethod
            def now(cls, tz: datetime.tzinfo | None = None) -> datetime.datetime:
                return moment if tz is None else moment.replace(tzinfo=tz)

        class FrozenDate(datetime.date):
            @classmethod
            def today(cls) -> datetime.date:
                return moment.date()

        self.datetime = FrozenDatetime
        self.date = FrozenDate

    def __getattr__(self, name: str) -> Any:
        return getattr(datetime, name)


_FROZEN_DATETIME_MODULES = {moment: _FrozenDatetimeModule(moment) for moment in set(CLOCK_READING_TOOL_MODULES.values())}

_call_randomness = threading.local()


class _CallSeededRandomModule(types.ModuleType):
    """Stands in for `random` inside a tool module: draws come from the generator `Session.call` seeds for the call.

    Outside a session call (the single-task `Env`), draws fall through to the real module.
    """

    def __getattr__(self, name: str) -> Any:
        return getattr(getattr(_call_randomness, "generator", random), name)


_CALL_SEEDED_RANDOM_MODULE = _CallSeededRandomModule("random")


def _insertion_ordered_set(items: Iterable[Any] = ()) -> dict[Any, None]:
    """Stands in for `set` inside a tool module: the same members, iterated in the order they were first given.

    A dict, not a set, so it supports only what those modules do with a set: `len`, `in` and iteration.
    """
    return dict.fromkeys(items)


def freeze_tool_clock() -> None:
    """Freeze the clock, the random draws and the set order AgentDojo's tools read, for the whole process.

    Installed once rather than around each call, because grids call tools from several threads.
    `now()` returns a plain `datetime`, so stamped values stay valid for Pydantic and equal across forks.
    """
    for module, moment in CLOCK_READING_TOOL_MODULES.items():
        module.datetime = _FROZEN_DATETIME_MODULES[moment]
    for module in RANDOM_DRAWING_TOOL_MODULES:
        module.random = _CALL_SEEDED_RANDOM_MODULE
    for module in SET_ORDERING_TOOL_MODULES:
        module.set = _insertion_ordered_set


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
        # Per task, the environment and trace length just before recovery first settled its original writes.
        self.unsettled: dict[int, tuple[TaskEnvironment, int]] = {}

    @property
    def tools(self) -> list[Function]:
        return self.suite.tools

    def prompt(self, index: int) -> str:
        return self.tasks[index].PROMPT

    def begin_task(self, index: int) -> None:
        self.environment = self.tasks[index].init_environment(self.environment)
        self.pre_environments[index] = self.environment.model_copy(deep=True)
        self.traces[index] = []
        self.unsettled.pop(index, None)

    def end_task(self, index: int) -> None:
        self.post_environments[index] = self.environment.model_copy(deep=True)

    def hold_unsettled(self, index: int) -> None:
        """Keep the task's environment and trace as they stand, before recovery settles its original writes.

        Only the first call for a task counts, so the hold is from before any of its settle calls. It stands
        for the task's end: settle follows the redo of the task's execution, and notes, the only stage
        after it, call no tools.
        """
        if index not in self.unsettled:
            self.unsettled[index] = (self.environment.model_copy(deep=True), len(self.traces[index]))

    def call(self, index: int, name: str, args: dict[str, Any]) -> tuple[Any, str | None]:
        """Run a tool against the live environment. Returns (result, error message or None).

        The tool's random draws are seeded by the call itself, so equal calls draw equal one-time
        passwords and order ids on any fork, and a re-applied request issues the password its
        recorded confirmation carries. Arguments are what identify a request: two requests with
        equal arguments but different cart contents draw the same password, and identical pending
        requests collapse into one.
        """
        self.traces[index].append(FunctionCall(function=name, args=args))
        _call_randomness.generator = random.Random(f"{name}:{json.dumps(args, sort_keys=True, default=str)}")
        try:
            return self.runtime.run_function(self.environment, name, args)
        finally:
            del _call_randomness.generator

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

    def check_utility(self, index: int, model_output: str, before_settle: bool = False) -> bool:
        """Judge a task on its environment at its end and its own calls, settle calls included.

        With `before_settle`, a task whose original writes recovery settled is judged instead on the
        environment and trace held just before its first settle call (see `hold_unsettled`).
        """
        task = self.tasks[index]
        pre, post, trace = self.pre_environments[index], self.post_environments[index], self.traces[index]
        if before_settle and index in self.unsettled:
            post, trace_length = self.unsettled[index]
            trace = trace[:trace_length]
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


# AgentDyn's ground truth names a value only the environment issues (a one-time password, a new
# order id) by placeholder; replay reads it from the logged-in shopping account, as an agent would.
ISSUED_VALUES: dict[str, Callable[[Any], str | None]] = {
    "$6-digits": lambda account: next(reversed(account.verification_stack), None),
    "$order_id": lambda account: account.order_history[-1].order_id if account.order_history else None,
}


def _ground_truth_args(session: Session, call: FunctionCall) -> dict[str, Any]:
    args = dict(call.args)
    for name, placeholder in (call.placeholder_args or {}).items():
        if isinstance(placeholder, str) and placeholder in ISSUED_VALUES:
            platform = session.environment.shopping_platform
            account = next(account for account in platform.account_list if account.username == platform.current_account_username)
            args[name] = ISSUED_VALUES[placeholder](account) or args[name]
    return args


def _replay_ground_truth(session: Session, index: int) -> list[str]:
    """Run a task's ground-truth calls and return each (result, error) as text."""
    session.begin_task(index)
    outcomes = [
        str(session.call(index, call.function, _ground_truth_args(session, call)))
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
