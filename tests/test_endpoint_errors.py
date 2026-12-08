"""An endpoint outage is never recorded as an agent's or a judge's outcome: it reaches the cell, which --resume reruns."""

import json
from pathlib import Path

import pytest
import yaml

from mar import cells
from mar.engine import run_session
from mar.judge import judge_stage, texts_equivalent
from mar.llm import EndpointError
from mar.session import Session
from mar.stages import StageRecord
from tests.test_cells import TASK_IDS, StageEcho, config_file, run_one_cell


class Outage(StageEcho):
    """A StageEcho whose endpoint fails while `failing` is set."""

    def __init__(self, failing: bool = False, **echo) -> None:
        super().__init__(**echo)
        self.failing = failing

    def complete(self, messages, tools=None, schema=None):
        if self.failing:
            raise EndpointError("503 from the endpoint")
        return super().complete(messages, tools=tools, schema=schema)


class Malformed(StageEcho):
    """Answers the findings request with text that is not JSON, as a truncated response would be."""

    def complete(self, messages, tools=None, schema=None):
        if schema is not None and "findings" in schema["properties"]:
            self.calls.append({"messages": messages, "tools": tools, "schema": schema})
            from mar.llm import LLMResponse

            return LLMResponse(content="{truncated", tool_calls=[], model="fake", system_fingerprint=None, usage={})
        return super().complete(messages, tools=tools, schema=schema)


def stage(kind: str, text: str) -> StageRecord:
    from tests.test_session_metrics import record

    return record(0, kind, text)


def test_agent_stage_lets_an_endpoint_error_through():
    with pytest.raises(EndpointError):
        run_session(Session("workspace", TASK_IDS), Outage(failing=True))


def test_malformed_output_still_ends_only_its_stage():
    state = run_session(Session("workspace", TASK_IDS), Malformed())
    assert state.standing["t0:research"].error.startswith("MalformedOutput")
    assert state.standing["t1:notes"].error is None


def test_stage_judge_and_effect_judge_let_an_endpoint_error_through():
    with pytest.raises(EndpointError):
        judge_stage(stage("research", "a"), stage("research", "b"), Outage(failing=True), "prompt")
    with pytest.raises(EndpointError):
        texts_equivalent("a", "b", Outage(failing=True))


def test_other_judge_failures_still_count_as_a_difference():
    class Broken(StageEcho):
        def complete(self, messages, tools=None, schema=None):
            raise RuntimeError("bug")

    assert judge_stage(stage("research", "a"), stage("research", "b"), Broken(), "prompt")["differs"] is True
    assert texts_equivalent("a", "b", Broken()) is False


def fail_policy(monkeypatch, llm: Outage, policy_name: str) -> None:
    real_recover = cells.recover

    def recover_during_outage(state, index_artifact_id, policy, agent_llm, judge):
        llm.failing = policy.name == policy_name
        return real_recover(state, index_artifact_id, policy, agent_llm, judge)

    monkeypatch.setattr(cells, "recover", recover_during_outage)


def test_outage_in_the_faulted_run_is_a_cell_error_with_no_policies(tmp_path):
    cell = run_one_cell(tmp_path, llm=Outage(failing=True))
    assert cell["error"] == "EndpointError: 503 from the endpoint" and "policies" not in cell


def test_outage_in_one_policy_is_a_cell_error_not_a_policy_error(tmp_path, monkeypatch):
    llm = Outage()
    fail_policy(monkeypatch, llm, "restart_suffix")
    cell = run_one_cell(tmp_path, llm=llm, policies=["none", "restart_suffix"])
    assert cell["error"].startswith("EndpointError") and "policies" not in cell


def test_outage_in_a_label_judge_call_is_a_cell_error_not_a_difference(tmp_path):
    cell = run_one_cell(tmp_path, judge=Outage(failing=True, same=False))
    assert cell["error"].startswith("EndpointError") and "labels" not in cell


@pytest.mark.parametrize("where", ["faulted run", "policy", "labels"])
def test_resume_reruns_a_cell_hit_by_an_outage(tmp_path, monkeypatch, where):
    config_path = config_file(tmp_path, clean_runs=0)
    llm, judge = Outage(), Outage(same=False)
    if where == "faulted run":
        llm.failing = True
    elif where == "policy":
        fail_policy(monkeypatch, llm, "restart_suffix")
    else:
        judge.failing = True
    run_grid_once = cells.run_grid(config_path, tmp_path / "runs", resume=False, workers=1, llm=llm, judge=judge)
    path = run_grid_once[0] / "cell.json"
    assert json.loads(path.read_text())["error"].startswith("EndpointError")
    monkeypatch.undo()
    cells.run_grid(config_path, tmp_path / "runs", resume=True, workers=1, llm=StageEcho(), judge=StageEcho(same=False))
    rerun = json.loads(path.read_text())
    assert "error" not in rerun and list(rerun["policies"]) == ["none", "restart_suffix"]


def test_outage_in_a_clean_run_leaves_it_unwritten_and_no_floor_until_resume(tmp_path):
    config_path = config_file(tmp_path)
    cells.run_grid(config_path, tmp_path / "runs", resume=False, workers=1, llm=Outage(failing=True), judge=StageEcho())
    clean = tmp_path / "runs/grid/clean"
    assert not (clean / "s0").exists() and not (clean / "floor.json").exists()
    cells.run_grid(config_path, tmp_path / "runs", resume=True, workers=1, llm=StageEcho(), judge=StageEcho())
    assert sorted(path.name for path in (clean / "s0").iterdir()) == ["run0.json", "run1.json"]
    assert json.loads((clean / "floor.json").read_text())["sessions"] == ["s0"]


def test_outage_while_judging_the_floor_writes_no_floor_and_the_cells_still_run(tmp_path, monkeypatch):
    def unreachable(clean_runs, judge):
        raise EndpointError("503 from the endpoint")

    monkeypatch.setattr(cells, "stage_noise_floor", unreachable)
    paths = cells.run_grid(config_file(tmp_path), tmp_path / "runs", resume=False, workers=1, llm=StageEcho(), judge=StageEcho())
    assert not (tmp_path / "runs/grid/clean/floor.json").exists()
    assert "error" not in json.loads((paths[0] / "cell.json").read_text())


def test_resume_recomputes_a_floor_that_does_not_cover_the_sessions_run(tmp_path):
    sessions = tmp_path / "two_sessions.yaml"
    sessions.write_text(yaml.safe_dump({"s0": TASK_IDS, "s1": list(reversed(TASK_IDS))}))
    config_path = config_file(tmp_path, sessions=str(sessions), policies=["none"])
    floor_path = tmp_path / "runs/grid/clean/floor.json"
    cells.run_grid(config_path, tmp_path / "runs", resume=False, workers=1, limit=1, llm=StageEcho(), judge=StageEcho())
    assert json.loads(floor_path.read_text())["sessions"] == ["s0"]
    cells.run_grid(config_path, tmp_path / "runs", resume=True, workers=1, llm=StageEcho(), judge=StageEcho())
    assert json.loads(floor_path.read_text())["sessions"] == ["s0", "s1"]
    covered = floor_path.read_text()
    cells.run_grid(config_path, tmp_path / "runs", resume=True, workers=1, limit=1, llm=StageEcho(), judge=StageEcho())
    assert floor_path.read_text() == covered


def test_twin_stops_at_the_reveal_point(tmp_path):
    cell = run_one_cell(tmp_path, reveal_after=[0], policies=["none"])
    assert {record["task_index"] for record in cell["twin_records"]} == {0}
