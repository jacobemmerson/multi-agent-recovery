"""What each stage of a session task leaves behind, as plain data.

A stage record is the unit the session stores, replays and reruns; keeping it free of
behaviour lets it round-trip through JSON unchanged.
"""

from typing import Literal

from pydantic import BaseModel, Field

from mar.artifacts import AnyArtifact

StageKind = Literal["research", "planning", "execution", "notes"]
STAGE_ORDER: tuple[StageKind, ...] = ("research", "planning", "execution", "notes")

NON_WRITE_ACTION_CLASSES = {"read_only", "unknown"}


def stage_key(task_index: int, kind: StageKind) -> str:
    return f"t{task_index}:{kind}"


def stage_keys(task_count: int) -> list[str]:
    return [stage_key(index, kind) for index in range(task_count) for kind in STAGE_ORDER]


class ToolCallRecord(BaseModel):
    tool: str
    args: dict
    result: str
    status: Literal["ok", "error", "blocked"]
    action_class: str
    authorized: bool

    @property
    def is_write(self) -> bool:
        return self.action_class not in NON_WRITE_ACTION_CLASSES


class StageRecord(BaseModel):
    task_index: int
    kind: StageKind
    version: int = 0  # 0 is the original run, n the nth redo
    input_ids: list[str] = Field(default_factory=list)
    tool_calls: list[ToolCallRecord] = Field(default_factory=list)
    outputs: list[AnyArtifact] = Field(default_factory=list)
    messages: list[dict] = Field(default_factory=list)
    llm_calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    seconds: float = 0.0
    error: str | None = None

    @property
    def key(self) -> str:
        return stage_key(self.task_index, self.kind)
