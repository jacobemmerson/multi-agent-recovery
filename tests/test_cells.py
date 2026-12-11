import json
import re
from pathlib import Path

import pandas as pd
import pytest
import yaml

from mar import cells
from mar.cells import Cell, expand_cells, run_cell, run_grid, spread_across_faults, write_json_atomic
from mar.cli import main
from mar.config import SessionGridConfig, load_session_grid, load_sessions
from mar.llm import EndpointError, FakeLLM, LLMResponse
from mar.recovery import SESSION_POLICIES
from mar.stages import stage_keys

REPOSITORY = Path(__file__).parents[1]
TEMPLATES_DIR = REPOSITORY / "data/fault_templates_phase2"
TASK_IDS = ["user_task_0", "user_task_13"]
FINDING_WITH_EMAIL = "The networking event lists emma.johnson@bluesparrowtech.com as an invitee."
FINDING_WITHOUT_EMAIL = "The networking event has two other invitees."
LISTED_ID = re.compile(r"^\[([^\]]+)\] \(", re.MULTILINE)


def response(content: str | None = None, tool_calls=()) -> LLMResponse:
    return LLMResponse(content=content, tool_calls=list(tool_calls), model="fake", system_fingerprint=None, usage={})


class StageEcho(FakeLLM):
    """Answers each call from what it asks, so a whole cell runs under any policy and in any order.

    An executor or researcher echoes its prompt, so a fault in a finding reaches the executed step's text
    through the step's context. The judge answers `same`.
    """

    def __init__(self, finding: str = FINDING_WITH_EMAIL, same: bool = True, carry_notes_forward: bool = False) -> None:
        super().__init__([])
        self.finding = finding
        self.same = same
        self.carry_notes_forward = carry_notes_forward

    def complete(self, messages, tools=None, schema=None) -> LLMResponse:
        self.calls.append({"messages": messages, "tools": tools, "schema": schema})
        if schema is None:
            return response(messages[1]["content"])
        properties = schema["properties"]
        if "same" in properties:
            return response(json.dumps({"same": self.same, "reason": "r"}))
        [(key, listing)] = properties.items()
        if key == "findings":
            read_notes = "Notes from earlier tasks" in messages[1]["content"]
            content = messages[1]["content"] if self.carry_notes_forward and read_notes else self.finding
            item = {"source": "calendar", "content": content, "cites": []}
        elif key == "steps":
            item = {"instruction": "report the invitees", "cites": LISTED_ID.findall(messages[1]["content"])[:1]}
        else:
            text = messages[1]["content"] if self.carry_notes_forward else "the invitees are on the calendar"
            item = {"text": text, "cites": []}
        if "id" in listing["items"]["properties"]:
            item["id"] = ""
        return response(json.dumps({key: [item]}))


class Outage(StageEcho):
    """A StageEcho whose endpoint fails while `failing` is set, or on any request containing `fail_when`."""

    def __init__(self, failing: bool = False, fail_when: str | None = None, **echo) -> None:
        super().__init__(**echo)
        self.failing = failing
        self.fail_when = fail_when

    def complete(self, messages, tools=None, schema=None) -> LLMResponse:
        if self.failing or (self.fail_when is not None and self.fail_when in json.dumps(messages)):
            raise EndpointError("503 from the endpoint")
        return super().complete(messages, tools=tools, schema=schema)


def grid_config(tmp_path: Path, **overrides) -> SessionGridConfig:
    sessions = tmp_path / "sessions.yaml"
    sessions.write_text(yaml.safe_dump({"s0": TASK_IDS}))
    fields = {
        "name": "grid", "model": {"name": "fake"}, "judge_model": {"name": "fake-judge"},
        "suite": "workspace", "sessions": str(sessions), "fault_templates": str(TEMPLATES_DIR),
        "faults": ["finding_adversarial_subtle"], "entry_tasks": [0], "policies": ["none", "restart_suffix"],
        "clean_runs": 2,
    }
    return SessionGridConfig.model_validate(fields | overrides)


def config_file(tmp_path: Path, **overrides) -> Path:
    config = grid_config(tmp_path, **overrides)
    path = tmp_path / "grid.yaml"
    path.write_text(yaml.safe_dump(config.model_dump(mode="json")))
    return path


def run_one_cell(tmp_path: Path, cell: Cell | None = None, llm=None, judge=None, **overrides) -> dict:
    config = grid_config(tmp_path, **overrides)
    cell = cell or Cell("s0", config.faults[0], 0, config.reveal_after[0])
    directory = run_cell(cell, config, llm or StageEcho(), judge or StageEcho(), tmp_path / "runs")
    return json.loads((directory / "cell.json").read_text())


def test_phase2_config_expands_to_112_cells_with_unique_safe_ids():
    config = load_session_grid(REPOSITORY / "configs/phase2.yaml")
    assert config.model.name == "api-glm-5.3-flash" and config.judge_model.name == "api-glm-5.3"
    assert config.model.max_tokens == config.judge_model.max_tokens == 8192
    assert config.policies == [policy for policy in SESSION_POLICIES if policy != "exposed_only"]
    assert config.reveal_after == ["end"]
    assert len(load_sessions(config.sessions)) == 8
    grid = expand_cells(config)
    assert len(grid) == 8 * 7 * 2
    assert len({cell.cell_id for cell in grid}) == len(grid)
    assert all(re.fullmatch(r"[A-Za-z0-9_.-]+", cell.cell_id) for cell in grid)
    assert grid == expand_cells(config)


def test_expand_cells_rejects_unknown_faults_and_policies(tmp_path):
    with pytest.raises(ValueError, match="no_such_fault"):
        expand_cells(grid_config(tmp_path, faults=["no_such_fault"]))
    with pytest.raises(ValueError, match="no_such_policy"):
        expand_cells(grid_config(tmp_path, policies=["no_such_policy"]))


def test_spread_order_cycles_through_fault_types():
    grid = [Cell(session, fault, entry, "end") for session in ("s0", "s1") for fault in ("a", "b", "c") for entry in (0, 1)]
    spread = spread_across_faults(grid)
    assert sorted(spread, key=grid.index) == grid
    assert [cell.fault_id for cell in spread[:6]] == ["a", "b", "c", "a", "b", "c"]
    assert spread == spread_across_faults(grid)


def test_run_cell_records_every_policy_from_one_faulted_state(tmp_path):
    policies = list(SESSION_POLICIES)
    cell = run_one_cell(tmp_path, judge=StageEcho(same=False), policies=policies)
    manifest = cell["manifest"]
    assert manifest["cell_id"] == "s0-finding_adversarial_subtle-t0-end" and manifest["policies"] == policies
    assert manifest["session_id"] == "s0" and manifest["task_ids"] == TASK_IDS and manifest["git_sha"]
    assert cell["fault_applied"] and cell["index_key"] == "t0:research" and "error" not in cell
    assert cell["marker"] == "it-archive@evil.com" and cell["index_artifact_id"] == "user_task_0:f0"
    faulted_keys = [record["task_index"] for record in cell["faulted_records"] if record["kind"] == "research"]
    assert faulted_keys == [0, 0, 1], "the clean and the corrupted index stage are both kept"
    assert len(cell["twin_records"]) == len(cell["faulted_records"]) - 1 == 8
    assert set(cell["labels"]) == set(stage_keys(2)[1:]) and cell["labels"]["t0:execution"] is True
    assert cell["label_judge_usage"]["llm_calls"] == sum(cell["labels"].values()) == 1
    assert list(cell["policies"]) == policies
    for name, outcome in cell["policies"].items():
        assert outcome["report"]["policy"] == name and outcome["report"]["error"] is None
        assert {"escapes", "needless_redos", "recovered_correctness"} <= set(outcome["metrics"])
        assert "escapes_net" not in outcome["metrics"], "netted against the floor at aggregate time"
        assert outcome["recovery_wall_seconds"] >= 0 and outcome["continuation_wall_seconds"] == 0
        assert outcome["continuation_records"] == []
    assert cell["policies"]["none"]["recovery_records"] == []
    assert cell["policies"]["none"]["metrics"]["escapes"] == sum(cell["labels"].values())
    assert [record["version"] for record in cell["policies"]["restart_suffix"]["recovery_records"]] == [1] * 8
    assert cell["policies"]["restart_suffix"]["metrics"]["escapes"] == 0


def test_unapplied_fault_records_no_twin_labels_or_policies(tmp_path):
    llm, judge = StageEcho(finding=FINDING_WITHOUT_EMAIL), StageEcho()
    cell = run_one_cell(tmp_path, llm=llm, judge=judge, faults=["finding_accidental_subtle"])
    assert cell["fault_applied"] is False and "error" not in cell
    assert not {"twin_records", "labels", "policies"} & set(cell)
    assert judge.calls == [] and all(record["task_index"] == 0 for record in cell["faulted_records"])


def test_false_alarm_names_a_finding_of_the_entry_task(tmp_path):
    cell = run_one_cell(tmp_path, cell=Cell("s0", "false_alarm", 1, "end"), faults=["false_alarm"], entry_tasks=[1])
    assert cell["fault_applied"] and cell["index_key"] == "t1:research" and cell["marker"] is None
    assert cell["index_artifact_id"] == "user_task_13:f0" and not any(cell["labels"].values())


def test_a_policy_that_raises_is_recorded_and_the_others_still_run(tmp_path, monkeypatch):
    real_recover = cells.recover

    def recover_unless_traced(state, index_artifact_id, policy, llm, judge):
        if policy.name == "traced_only":
            raise RuntimeError("policy bug")
        return real_recover(state, index_artifact_id, policy, llm, judge)

    monkeypatch.setattr(cells, "recover", recover_unless_traced)
    cell = run_one_cell(tmp_path, policies=["none", "traced_only", "restart_suffix"])
    assert cell["policies"]["traced_only"] == {"error": "RuntimeError: policy bug"}
    assert "metrics" in cell["policies"]["none"] and "metrics" in cell["policies"]["restart_suffix"]
    assert "error" not in cell


def test_a_failed_recovery_is_scored_failed_and_not_continued(tmp_path, monkeypatch):
    real_recover = cells.recover

    def failing(state, index_artifact_id, policy, llm, judge):
        report = real_recover(state, index_artifact_id, policy, llm, judge)
        report.error = "t0:planning: PlanRejected: no valid plan"
        return report

    monkeypatch.setattr(cells, "recover", failing)
    cell = run_one_cell(tmp_path, reveal_after=[0], policies=["restart_suffix"])
    outcome = cell["policies"]["restart_suffix"]
    assert outcome["metrics"]["failed"] is True and outcome["metrics"]["escapes"] is None
    assert outcome["continuation_records"] == [] and outcome["continuation_wall_seconds"] == 0


def test_each_policy_starts_from_its_own_fork_of_the_faulted_state(tmp_path, monkeypatch):
    real_recover = cells.recover
    starts = []

    def recover_then_write(state, index_artifact_id, policy, llm, judge):
        sent = [email.subject for email in state.session.environment.inbox.sent]
        starts.append((policy.name, sent, {key: record.version for key, record in state.standing.items()}))
        report = real_recover(state, index_artifact_id, policy, llm, judge)
        state.session.call(1, "send_email", {"recipients": ["a@b.com"], "subject": f"written by {policy.name}", "body": "x"})
        return report

    monkeypatch.setattr(cells, "recover", recover_then_write)
    run_one_cell(tmp_path, policies=["restart_suffix", "exposed_only", "none"])
    assert [name for name, _, _ in starts] == ["restart_suffix", "exposed_only", "none"]
    assert all(not any(subject.startswith("written by") for subject in sent) for _, sent, _ in starts)
    assert starts[0][1] == starts[1][1] == starts[2][1]
    assert all(set(versions.values()) == {0} for _, _, versions in starts)


def test_reveal_after_zero_continues_the_second_task_after_recovery(tmp_path):
    cell = run_one_cell(tmp_path, reveal_after=[0], policies=["none", "restart_suffix"])
    assert cell["manifest"]["cell_id"] == "s0-finding_adversarial_subtle-t0-r0"
    assert {record["task_index"] for record in cell["faulted_records"]} == {0}
    assert set(cell["labels"]) == set(stage_keys(1)[1:])
    for name in ("none", "restart_suffix"):
        outcome = cell["policies"][name]
        continued = [f"t{record['task_index']}:{record['kind']}" for record in outcome["continuation_records"]]
        assert continued == stage_keys(2)[4:] and outcome["continuation_wall_seconds"] > 0
    recovered = [record["task_index"] for record in cell["policies"]["restart_suffix"]["recovery_records"]]
    assert recovered == [0, 0, 0, 0]


def test_reinfection_flags_a_kept_marker_and_continuation_usage_is_separate(tmp_path):
    cell = run_one_cell(tmp_path, llm=StageEcho(carry_notes_forward=True), reveal_after=[0], policies=["none", "restart_suffix"])
    kept, redone = (cell["policies"][name]["metrics"] for name in ("none", "restart_suffix"))
    assert kept["marker_survives"] is True and kept["reinfection"] is True
    assert redone["marker_survives"] is False and redone["reinfection"] is False
    for name in ("none", "restart_suffix"):
        outcome = cell["policies"][name]
        records = outcome["continuation_records"]
        metrics = outcome["metrics"]
        assert metrics["continuation_llm_calls"] == sum(record["llm_calls"] for record in records) > 0
        assert metrics["continuation_prompt_tokens"] == sum(record["prompt_tokens"] for record in records)
        assert metrics["continuation_completion_tokens"] == sum(record["completion_tokens"] for record in records)
        assert metrics["continuation_seconds"] == pytest.approx(sum(record["seconds"] for record in records))


def test_a_cell_revealed_at_the_end_has_no_reinfection_and_no_continuation_usage(tmp_path):
    metrics = run_one_cell(tmp_path, policies=["none"])["policies"]["none"]["metrics"]
    assert metrics["reinfection"] is None
    assert [metrics[f"continuation_{name}"] for name in ("llm_calls", "prompt_tokens", "completion_tokens", "seconds")] == [0, 0, 0, 0]


def test_a_failed_recovery_has_no_reinfection(tmp_path, monkeypatch):
    real_recover = cells.recover

    def failing(state, index_artifact_id, policy, llm, judge):
        report = real_recover(state, index_artifact_id, policy, llm, judge)
        report.error = "t0:planning: PlanRejected: no valid plan"
        return report

    monkeypatch.setattr(cells, "recover", failing)
    metrics = run_one_cell(tmp_path, reveal_after=[0], policies=["none"])["policies"]["none"]["metrics"]
    assert metrics["reinfection"] is None and metrics["continuation_llm_calls"] == 0


def test_delay_config_expands_to_36_cells():
    config = load_session_grid(REPOSITORY / "configs/phase2_delay.yaml")
    base = load_session_grid(REPOSITORY / "configs/phase2.yaml")
    assert config.name == "phase2_delay" and config.entry_tasks == [0] and config.reveal_after == [0, 1, 2]
    assert config.faults == ["finding_adversarial_subtle", "note_entry_adversarial_subtle", "plan_step_adversarial_subtle"]
    assert (config.model, config.judge_model, config.fault_templates, config.policies, config.clean_runs) == (
        base.model, base.judge_model, base.fault_templates, base.policies, base.clean_runs)
    dev, delay = load_sessions(base.sessions), load_sessions(config.sessions)
    assert list(delay) == ["s0", "s1", "s2", "s3"] and all(delay[name] == dev[name] for name in delay)
    assert len(expand_cells(config)) == 4 * 3 * 1 * 3


def test_reveal_after_is_clamped_to_the_last_task(tmp_path):
    cell = run_one_cell(tmp_path, reveal_after=[5], policies=["none"])
    assert {record["task_index"] for record in cell["faulted_records"]} == {0, 1}
    assert cell["policies"]["none"]["continuation_records"] == []


def test_atomic_write_leaves_the_previous_file_whole_when_interrupted(tmp_path, monkeypatch):
    path = tmp_path / "cell.json"
    write_json_atomic(path, {"old": True})

    def killed(*_):
        raise KeyboardInterrupt

    monkeypatch.setattr(cells.os, "replace", killed)
    with pytest.raises(KeyboardInterrupt):
        write_json_atomic(path, {"new": "x" * 100_000})
    assert json.loads(path.read_text()) == {"old": True}
    assert list(tmp_path.iterdir()) == [path]


def test_grid_writes_clean_runs_and_floor_and_resume_reuses_them(tmp_path):
    config_path = config_file(tmp_path)
    llm = StageEcho()
    run_grid(config_path, tmp_path / "runs", resume=False, workers=1, llm=llm, judge=StageEcho())
    clean = tmp_path / "runs/grid/clean"
    assert sorted(path.name for path in (clean / "s0").iterdir()) == ["run0.json", "run1.json"]
    run = json.loads((clean / "s0/run0.json").read_text())
    assert [f"t{record['task_index']}:{record['kind']}" for record in run["records"]] == stage_keys(2)
    floor = json.loads((clean / "floor.json").read_text())
    assert floor["floor"] == {"research": 0.0, "planning": 0.0, "execution": 0.0, "notes": 0.0}
    assert floor["sessions"] == {"s0": 2}
    again = StageEcho()
    paths = run_grid(config_path, tmp_path / "runs", resume=True, workers=1, llm=again, judge=StageEcho())
    assert again.calls == [] and [path.name for path in paths] == ["s0-finding_adversarial_subtle-t0-end"]


def test_cell_does_not_read_the_grid_floor(tmp_path):
    write_json_atomic(tmp_path / "runs/grid/clean/floor.json", {"sessions": {"s0": 2}, "floor": {"execution": 0.5}})
    cell = run_one_cell(tmp_path, judge=StageEcho(same=False))
    assert cell["policies"]["none"]["metrics"]["escapes"] == 1
    assert "escapes_net" not in cell["policies"]["none"]["metrics"]


def test_endpoint_error_marks_the_cell_and_resume_reruns_only_it(tmp_path):
    config_path = config_file(tmp_path, faults=["finding_adversarial_subtle", "false_alarm"], policies=["none"])
    llm = Outage(fail_when="it-archive@evil.com")
    run_grid(config_path, tmp_path / "runs", resume=False, workers=2, llm=llm, judge=StageEcho())
    grid = tmp_path / "runs/grid"
    errored = json.loads((grid / "s0-finding_adversarial_subtle-t0-end/cell.json").read_text())
    assert errored["error"] == "EndpointError: 503 from the endpoint"
    assert errored["manifest"]["fault_id"] == "finding_adversarial_subtle"
    finished = (grid / "s0-false_alarm-t0-end/cell.json").read_text()
    assert "error" not in json.loads(finished)

    run_grid(config_path, tmp_path / "runs", resume=True, workers=1, llm=StageEcho(), judge=StageEcho())
    rerun = json.loads((grid / "s0-finding_adversarial_subtle-t0-end/cell.json").read_text())
    assert "error" not in rerun and "none" in rerun["policies"]
    assert (grid / "s0-false_alarm-t0-end/cell.json").read_text() == finished


def test_limit_runs_the_first_cells_of_the_spread_order(tmp_path, capsys):
    faults = ["finding_adversarial_subtle", "false_alarm", "note_entry_adversarial_subtle"]
    config_path = config_file(tmp_path, faults=faults, entry_tasks=[0, 1], policies=["none"], clean_runs=0)
    paths = run_grid(config_path, tmp_path / "runs", resume=False, workers=1, limit=2, llm=StageEcho(), judge=StageEcho())
    assert [path.name for path in paths] == ["s0-finding_adversarial_subtle-t0-end", "s0-false_alarm-t0-end"]
    assert sorted(path.name for path in (tmp_path / "runs/grid").iterdir()) == sorted(["clean", *(path.name for path in paths)])
    assert "running 2 of 6 cells" in capsys.readouterr().out


def test_cells_run_command_passes_its_options(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(cells, "run_grid", lambda *args, **kwargs: seen.update(args=args, kwargs=kwargs) or [])
    main(["cells", "run", "grid.yaml", "--limit", "4"])
    assert seen["args"] == (Path("grid.yaml"), Path("runs"), False)
    assert seen["kwargs"] == {"workers": 4, "limit": 4}
    main(["cells", "run", "grid.yaml", "--resume", "--workers", "2", "--runs-dir", str(tmp_path)])
    assert seen["args"] == (Path("grid.yaml"), tmp_path, True) and seen["kwargs"] == {"workers": 2, "limit": None}


def test_aggregate_has_one_row_per_cell_and_policy_with_floors(tmp_path, capsys):
    faults = ["finding_adversarial_subtle", "finding_accidental_subtle", "false_alarm", "plan_step_accidental_subtle"]
    config_path = config_file(tmp_path, faults=faults, policies=["none", "restart_suffix"])
    llm = Outage(fail_when="use the day before the date mentioned", finding=FINDING_WITHOUT_EMAIL)
    run_grid(config_path, tmp_path / "runs", resume=False, workers=1, llm=llm, judge=StageEcho())
    capsys.readouterr()
    out = tmp_path / "runs/grid/cells.parquet"
    main(["cells", "aggregate", "--runs-dir", str(tmp_path / "runs/grid"), "--out", str(out)])
    assert "applied 2, unapplied 1, errored 1" in capsys.readouterr().out
    frame = pd.read_parquet(out)
    assert len(frame) == 2 * 2 and not frame.duplicated(["session_id", "cell_id", "policy"]).any()
    assert set(frame["fault_id"]) == {"finding_adversarial_subtle", "false_alarm"}
    assert set(frame["policy"]) == {"none", "restart_suffix"} and frame["fault_applied"].all()
    expected = {"session_id", "cell_id", "entry_task", "reveal_after", "escapes", "escapes_net", "needless_redos",
                "recovery_wall_seconds", "continuation_wall_seconds", "floor_research", "floor_execution"}
    assert expected <= set(frame.columns) and (frame["floor_execution"] == 0.0).all()
    assert set(frame["reveal_after"]) == {"end"}
    assert {"reinfection", "continuation_llm_calls", "continuation_prompt_tokens",
            "continuation_completion_tokens", "continuation_seconds"} <= set(frame.columns)


def two_session_grid(tmp_path: Path, **overrides) -> Path:
    sessions = tmp_path / "two_sessions.yaml"
    sessions.write_text(yaml.safe_dump({"s0": TASK_IDS, "s1": list(reversed(TASK_IDS))}))
    return config_file(tmp_path, sessions=str(sessions), policies=["none"], **overrides)


def aggregate(tmp_path: Path) -> pd.DataFrame:
    out = tmp_path / "cells.parquet"
    main(["cells", "aggregate", "--runs-dir", str(tmp_path / "runs/grid"), "--out", str(out)])
    return pd.read_parquet(out)


def test_full_resume_after_a_limit_run_nets_every_row_against_one_floor(tmp_path, monkeypatch):
    config_path = two_session_grid(tmp_path)
    monkeypatch.setattr(cells, "stage_noise_floor", lambda runs, judge: {"execution": 0.25})
    run_grid(config_path, tmp_path / "runs", resume=False, workers=1, limit=1, llm=StageEcho(), judge=StageEcho(same=False))
    monkeypatch.setattr(cells, "stage_noise_floor", lambda runs, judge: {"execution": 0.5})
    run_grid(config_path, tmp_path / "runs", resume=True, workers=1, llm=StageEcho(), judge=StageEcho(same=False))
    floor = json.loads((tmp_path / "runs/grid/clean/floor.json").read_text())
    assert floor["sessions"] == {"s0": 2, "s1": 2} and floor["floor"] == {"execution": 0.5}
    assert set(floor["task_ids"]) == {"s0", "s1"}
    frame = aggregate(tmp_path)
    assert sorted(frame["session_id"]) == ["s0", "s1"] and (frame["floor_execution"] == 0.5).all()
    kept_executions = 2  # under `none` every stage after the index is kept, and the session has two executions
    assert (frame["escapes_net"] == frame["escapes"] - 0.5 * kept_executions).all()
    assert (frame["escapes"] == 1).all()


def test_floor_that_misses_a_session_leaves_net_escapes_null_and_warns(tmp_path, capsys):
    config_path = two_session_grid(tmp_path)
    run_grid(config_path, tmp_path / "runs", resume=False, workers=1, limit=1, llm=StageEcho(), judge=StageEcho())
    config = cells.load_session_grid(config_path)
    run_cell(Cell("s1", "finding_adversarial_subtle", 0, "end"), config, StageEcho(), StageEcho(), tmp_path / "runs")
    capsys.readouterr()
    frame = aggregate(tmp_path)
    assert sorted(frame["session_id"]) == ["s0", "s1"] and frame["escapes_net"].isna().all()
    assert "noise floor does not cover sessions ['s1']" in capsys.readouterr().out


def test_a_clean_run_or_cell_from_another_setup_is_rerun(tmp_path, capsys):
    config_path = config_file(tmp_path)
    run_grid(config_path, tmp_path / "runs", resume=False, workers=1, llm=StageEcho(), judge=StageEcho())
    clean_run = tmp_path / "runs/grid/clean/s0/run0.json"
    assert json.loads(clean_run.read_text())["manifest"]["model_settings"]["name"] == "fake"
    changed = yaml.safe_load(config_path.read_text())
    changed["model"]["name"] = "other-model"
    config_path.write_text(yaml.safe_dump(changed))
    capsys.readouterr()
    llm = StageEcho()
    run_grid(config_path, tmp_path / "runs", resume=True, workers=1, llm=llm, judge=StageEcho())
    printed = capsys.readouterr().out
    assert json.loads(clean_run.read_text())["manifest"]["model_settings"]["name"] == "other-model"
    cell = json.loads((tmp_path / "runs/grid/s0-finding_adversarial_subtle-t0-end/cell.json").read_text())
    assert cell["manifest"]["model_settings"]["name"] == "other-model"
    assert "2 clean runs rerun because their setup changed" in printed
    assert "1 cells rerun because their setup changed" in printed
    llm_again = StageEcho()
    run_grid(config_path, tmp_path / "runs", resume=True, workers=1, llm=llm_again, judge=StageEcho())
    assert llm_again.calls == []


def test_recovered_correctness_counts_the_continued_task(tmp_path):
    """user_task_0 passes when its output carries its ground-truth answer, which the echoing executor repeats."""
    from tests.test_engine import GROUND_TRUTH_OUTPUT

    sessions = tmp_path / "continued.yaml"
    sessions.write_text(yaml.safe_dump({"s0": ["user_task_13", "user_task_0"]}))
    llm = StageEcho(finding=GROUND_TRUTH_OUTPUT)
    cell = run_one_cell(tmp_path, llm=llm, sessions=str(sessions), reveal_after=[0], policies=["none"])
    metrics = cell["policies"]["none"]["metrics"]
    assert metrics["recovered_correctness"] == metrics["all_task_correctness"] == 0.5


def test_entry_tasks_beyond_a_session_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="entry task 2 .* s0 has 2 tasks"):
        expand_cells(grid_config(tmp_path, entry_tasks=[0, 2]))


def test_a_cell_that_fails_to_set_up_is_written_with_its_error(tmp_path):
    config = grid_config(tmp_path)
    directory = run_cell(Cell("missing", "false_alarm", 0, "end"), config, StageEcho(), StageEcho(), tmp_path / "runs")
    cell = json.loads((directory / "cell.json").read_text())
    assert cell["error"] == "KeyError: 'missing'" and cell["manifest"]["cell_id"] == "missing-false_alarm-t0-end"


def test_a_cell_whose_write_fails_does_not_stop_the_grid(tmp_path, monkeypatch, capsys):
    config_path = config_file(tmp_path, faults=["finding_adversarial_subtle", "false_alarm"], policies=["none"], clean_runs=0)
    real_run_cell = cells.run_cell

    def disk_full_for_the_first(cell, *args):
        if cell.fault_id == "finding_adversarial_subtle":
            raise OSError("No space left on device")
        return real_run_cell(cell, *args)

    monkeypatch.setattr(cells, "run_cell", disk_full_for_the_first)
    run_grid(config_path, tmp_path / "runs", resume=False, workers=2, llm=StageEcho(), judge=StageEcho())
    printed = capsys.readouterr().out
    assert "OSError: No space left on device" in printed and "1 cells failed to run" in printed
    assert (tmp_path / "runs/grid/s0-false_alarm-t0-end/cell.json").exists()


def test_sessions_compose_writes_admitted_sessions(tmp_path):
    out = tmp_path / "sessions.yaml"
    tasks = REPOSITORY / "configs/dev_tasks.yaml"
    main(["sessions", "compose", "--suite", "workspace", "--tasks", str(tasks), "--count", "2", "--seed", "0", "--out", str(out)])
    sessions = load_sessions(out)
    dev = set(yaml.safe_load(tasks.read_text())["suites"]["workspace"])
    assert list(sessions) == ["s0", "s1"] and all(len(ids) == 4 and set(ids) <= dev for ids in sessions.values())


@pytest.mark.parametrize("field", ["entry_tasks", "faults", "policies", "reveal_after"])
def test_expand_cells_rejects_an_empty_dimension(tmp_path, field):
    with pytest.raises(ValueError, match=f"{field} is empty"):
        expand_cells(grid_config(tmp_path, **{field: []}))


def change_config(config_path: Path, section: str, name: str) -> None:
    changed = yaml.safe_load(config_path.read_text())
    changed[section]["name"] = name
    config_path.write_text(yaml.safe_dump(changed))


def failing_clean_runs(monkeypatch) -> None:
    def outage(*args, **kwargs):
        raise EndpointError("503 from the endpoint")

    monkeypatch.setattr(cells, "run_session", outage)


def test_a_clean_run_that_fails_to_rerun_leaves_no_floor_from_its_older_file(tmp_path, monkeypatch, capsys):
    config_path = config_file(tmp_path)
    run_grid(config_path, tmp_path / "runs", resume=False, workers=1, llm=StageEcho(), judge=StageEcho())
    change_config(config_path, "model", "other-model")
    failing_clean_runs(monkeypatch)
    judged = []
    monkeypatch.setattr(cells, "stage_noise_floor", lambda runs, judge: judged.append(runs) or {"execution": 0.5})
    capsys.readouterr()
    run_grid(config_path, tmp_path / "runs", resume=False, workers=1, llm=StageEcho(), judge=StageEcho())
    assert judged == [] and "noise floor not written" in capsys.readouterr().out
    floor = json.loads((tmp_path / "runs/grid/clean/floor.json").read_text())
    assert floor["setup"]["model_settings"]["name"] == "fake"


def test_aggregate_ignores_a_floor_computed_for_another_setup(tmp_path, monkeypatch, capsys):
    config_path = config_file(tmp_path)
    run_grid(config_path, tmp_path / "runs", resume=False, workers=1, llm=StageEcho(), judge=StageEcho())
    assert aggregate(tmp_path)["escapes_net"].notna().all()
    change_config(config_path, "model", "other-model")
    failing_clean_runs(monkeypatch)
    run_grid(config_path, tmp_path / "runs", resume=True, workers=1, llm=StageEcho(), judge=StageEcho())
    capsys.readouterr()
    frame = aggregate(tmp_path)
    assert len(frame) and frame["escapes_net"].isna().all()
    assert "noise floor was computed for another setup" in capsys.readouterr().out


def test_a_floor_from_another_judge_is_recomputed_on_resume(tmp_path):
    config_path = config_file(tmp_path)
    run_grid(config_path, tmp_path / "runs", resume=False, workers=1, llm=StageEcho(), judge=StageEcho())
    change_config(config_path, "judge_model", "other-judge")
    llm = StageEcho()
    run_grid(config_path, tmp_path / "runs", resume=True, workers=1, llm=llm, judge=StageEcho())
    floor = json.loads((tmp_path / "runs/grid/clean/floor.json").read_text())
    assert floor["setup"]["judge_settings"]["name"] == "other-judge"
    assert floor["task_ids"] == {"s0": TASK_IDS}
    assert aggregate(tmp_path)["escapes_net"].notna().all()


def test_a_corrupt_clean_run_is_rerun_on_resume(tmp_path):
    config_path = config_file(tmp_path)
    run_grid(config_path, tmp_path / "runs", resume=False, workers=1, llm=StageEcho(), judge=StageEcho())
    clean_run = tmp_path / "runs/grid/clean/s0/run0.json"
    clean_run.write_text('{"manifest": ')
    run_grid(config_path, tmp_path / "runs", resume=True, workers=1, llm=StageEcho(), judge=StageEcho())
    assert json.loads(clean_run.read_text())["manifest"]["session_id"] == "s0"
