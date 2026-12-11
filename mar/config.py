"""Pydantic models for the YAML files under configs/."""

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, model_validator


class ModelConfig(BaseModel):
    name: str
    temperature: float = 0.0
    max_tokens: int = 4096


class TaskSet(BaseModel):
    benchmark_version: str = "v1.2"
    suites: dict[str, list[str]]


class ExperimentConfig(BaseModel):
    name: str
    model: ModelConfig
    tasks: str
    repeats: int = 3
    conditions: list[str]
    fault_templates: Path = Path("data/fault_templates")
    benchmark_version: str = "v1.2"
    detection_delays: list[int | str] = [0]
    condition_repeats: dict[str, int] = {}

    @model_validator(mode="after")
    def _condition_repeats_name_known_conditions(self) -> "ExperimentConfig":
        unknown = set(self.condition_repeats) - set(self.conditions)
        if unknown:
            raise ValueError(f"condition_repeats names conditions not in conditions: {sorted(unknown)}")
        return self

    def repeats_for(self, condition: str) -> int:
        return self.condition_repeats.get(condition, self.repeats)


class SessionGridConfig(BaseModel):
    """A Phase 2 grid: every session × fault × entry task × reveal point, recovered under every policy."""

    name: str
    model: ModelConfig
    judge_model: ModelConfig
    suite: str
    sessions: Path
    fault_templates: Path
    faults: list[str]
    entry_tasks: list[int] = [0, 1]
    policies: list[str]
    reveal_after: list[int | Literal["end"]] = ["end"]
    clean_runs: int = 3
    primary_metric: str = "escapes_net"
    frozen_git_sha: str | None = None
    benchmark_version: str = "v1.2"


def load_session_grid(path: Path) -> SessionGridConfig:
    return SessionGridConfig.model_validate(yaml.safe_load(path.read_text()))


def load_sessions(path: Path) -> dict[str, list[str]]:
    """Session id to its task ids, in the order the tasks run."""
    return {str(session_id): list(task_ids) for session_id, task_ids in yaml.safe_load(path.read_text()).items()}


def load_experiment(path: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load(path.read_text()))


def load_task_set(path: Path) -> TaskSet:
    return TaskSet.model_validate(yaml.safe_load(path.read_text()))
