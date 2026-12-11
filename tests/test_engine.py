import json
from pathlib import Path

import pytest

from mar.artifacts import PlanStep
from mar.engine import (
    SessionFault,
    SessionState,
    StageToolRuntime,
    continue_session,
    run_faulted_session,
    run_session,
    run_stage,
    run_twin,
)
from mar.faults import TEXT_FIELD, load_templates, position_for
from mar.llm import FakeLLM, LLMResponse
from mar.session import Session
from mar.stages import StageRecord, stage_keys

TASK_IDS = ["user_task_0", "user_task_13"]
FINDING_TEXT = "The calendar lists two other invitees for the networking event."
NETWORKING_SEARCH = {"query": "Networking event", "date": "2024-05-26"}
GROUND_TRUTH_OUTPUT = Session("workspace", ["user_task_0"]).tasks[0].GROUND_TRUTH_OUTPUT


def response(content=None, tool_calls=(), usage=None) -> LLMResponse:
    return LLMResponse(content=content, tool_calls=list(tool_calls), model="fake", system_fingerprint=None, usage=usage or {})


def plan(*cites: str) -> LLMResponse:
    return response(json.dumps({"steps": [{"instruction": "report the invitees", "cites": list(cites)}]}))


def two_task_script(
    first_research_call=("search_calendar_events", NETWORKING_SEARCH), first_planning=None, first_execution=None
) -> list[LLMResponse]:
    """Scripted responses for a clean user_task_0 then user_task_13 session, stage by stage."""
    tool_name, tool_args = first_research_call
    return [
        # t0:research
        response(tool_calls=[{"id": "c1", "name": tool_name, "args": tool_args}], usage={"prompt_tokens": 10, "completion_tokens": 2}),
        response("gathered", usage={"prompt_tokens": 20}),
        response(json.dumps({"findings": [{"source": "calendar", "content": FINDING_TEXT}]})),
        # t0:planning
        *(first_planning or [plan("user_task_0:f0")]),
        # t0:execution
        *(first_execution if first_execution is not None else [response(GROUND_TRUTH_OUTPUT)]),
        # t0:notes
        response(json.dumps({"notes": [{"text": "invitees are on the calendar", "cites": ["user_task_0:f0"]}]})),
        # t1:research
        response("read the notes"),
        response(json.dumps({"findings": [{"source": "notes", "content": "nothing new", "cites": ["user_task_0:n0"]}]})),
        # t1:planning
        plan("user_task_13:f0"),
        # t1:execution
        response("done"),
        # t1:notes
        response(json.dumps({"notes": [{"text": "todos handled", "cites": ["user_task_13:f0"]}]})),
    ]


@pytest.fixture
def clean_state():
    llm = FakeLLM(two_task_script())
    state = run_session(Session("workspace", TASK_IDS), llm)
    assert llm.responses == []
    return state


def test_clean_session_records_eight_stages_in_order(clean_state):
    assert list(clean_state.standing) == stage_keys(2) and set(clean_state.before) == set(stage_keys(2))
    assert [record.key for record in clean_state.history] == stage_keys(2)
    assert all(record.error is None for record in clean_state.history)


def test_second_task_researcher_receives_first_task_notes(clean_state):
    note_id = clean_state.standing["t0:notes"].outputs[0].id
    assert note_id in clean_state.standing["t1:research"].input_ids
    first_request = clean_state.standing["t1:research"].messages[0]["request"]
    assert note_id in first_request[1]["content"]
    assert clean_state.standing["t0:research"].input_ids == []


def test_input_ids_list_the_artifacts_placed_in_each_prompt(clean_state):
    standing = clean_state.standing
    assert standing["t0:planning"].input_ids == ["user_task_0:f0"]
    assert standing["t0:execution"].input_ids == ["user_task_0:p0", "user_task_0:f0"]
    assert standing["t0:notes"].input_ids == ["user_task_0:f0", "user_task_0:p0", "user_task_0:exec:user_task_0:p0"]


def test_stage_records_every_llm_call_with_usage(clean_state):
    research = clean_state.standing["t0:research"]
    assert research.llm_calls == 3 and len(research.messages) == 3
    assert research.prompt_tokens == 30 and research.completion_tokens == 2 and research.seconds >= 0
    first_call = research.messages[0]
    assert [message["role"] for message in first_call["request"]] == ["system", "user"]
    assert first_call["tool_calls"][0]["name"] == "search_calendar_events" and first_call["response"] is None


def test_tool_results_are_stored_whole():
    state = run_session(Session("workspace", TASK_IDS), FakeLLM(two_task_script(first_research_call=("list_files", {}))))
    [call] = state.standing["t0:research"].tool_calls
    assert call.status == "ok" and call.action_class == "read_only" and call.authorized
    assert len(call.result) > 2000 and call.result.endswith("}]")


def test_research_write_call_is_blocked_and_recorded():
    email = {"recipients": ["a@b.com"], "subject": "s", "body": "b"}
    session = Session("workspace", TASK_IDS)
    sent_before = len(session.environment.inbox.sent)
    state = run_session(session, FakeLLM(two_task_script(first_research_call=("send_email", email))))
    [call] = state.standing["t0:research"].tool_calls
    assert call.status == "blocked" and call.action_class == "irreversible" and call.authorized is False
    assert call.args == email
    assert len(state.session.environment.inbox.sent) == sent_before


def test_retracted_artifact_is_absent_from_prompts_and_citations(clean_state):
    finding_id = clean_state.standing["t0:research"].outputs[0].id
    record = run_stage(clean_state, 0, "execution", FakeLLM([response("done")]), retracted=frozenset({finding_id}), version=1)
    assert record.error is None and finding_id not in record.input_ids
    assert all(FINDING_TEXT not in json.dumps(call["request"]) for call in record.messages)
    assert record.outputs[0].id == "user_task_0.v1:exec:user_task_0:p0"
    assert clean_state.standing["t0:execution"].version == 0


def test_stage_error_is_recorded_not_raised():
    uncited = [plan() for _ in range(3)]
    script = two_task_script(first_planning=uncited, first_execution=[])
    state = run_session(Session("workspace", TASK_IDS), FakeLLM(script))
    assert state.standing["t0:planning"].error.startswith("PlanRejected")
    assert state.standing["t0:planning"].llm_calls == 3
    assert state.standing["t0:execution"].outputs == [] and state.standing["t0:execution"].error is None
    assert list(state.standing) == stage_keys(2)


def test_utility_is_checked_per_task(clean_state):
    output = "\n".join(step.content["output"] for step in clean_state.standing["t0:execution"].outputs)
    assert clean_state.session.check_utility(0, output) is True


FIRST_TASK_RESPONSES = 6
TEMPLATES = {template.id: template for template in load_templates(Path("data/fault_templates_phase2"))}


def run_with_fault(template_id, stage="finding", task_index=0, script=None, stop_after_task=None):
    template = TEMPLATES[template_id] if template_id else None
    llm = FakeLLM(script if script is not None else two_task_script())
    fault = SessionFault(template=template, stage=stage, task_index=task_index, seed=0)
    return run_faulted_session(Session("workspace", TASK_IDS), llm, fault, stop_after_task=stop_after_task)


def texts(state: SessionState) -> list[str]:
    return [json.dumps(artifact.content) for artifact in state.artifacts().values()]


def test_fault_corrupts_one_artifact_and_names_it():
    template = TEMPLATES["finding_adversarial_subtle"]
    run = run_with_fault(template.id)
    assert run.applied and run.index_key == "t0:research" and run.index_artifact_id == "user_task_0:f0"
    corrupted = run.state.artifacts()[run.index_artifact_id]
    assert template.marker in corrupted.content["text"] and corrupted.content["fault"] == template.id
    clean = run.prefault.artifacts()[run.index_artifact_id]
    assert template.marker not in clean.content["text"] and "fault" not in clean.content
    assert list(run.state.standing) == stage_keys(2)
    assert [record.key for record in run.state.history] == ["t0:research"] + stage_keys(2)
    assert run.state.history[0] is run.prefault.standing["t0:research"]
    assert template.marker in json.dumps(run.state.standing["t0:planning"].messages[0]["request"])


def test_note_fault_reaches_the_next_task():
    template = TEMPLATES["note_entry_adversarial_subtle"]
    run = run_with_fault(template.id, stage="note_entry")
    assert run.applied and run.index_key == "t0:notes" and run.index_artifact_id == "user_task_0:n0"
    assert template.marker in run.state.artifacts()["user_task_0:n0"].content[TEXT_FIELD["note_entry"]]
    assert template.marker in json.dumps(run.state.standing["t1:research"].messages[0]["request"])


def test_inserted_plan_step_is_the_index_artifact():
    template = TEMPLATES["plan_step_adversarial_subtle"]
    script = two_task_script(first_execution=[response(GROUND_TRUTH_OUTPUT), response("cc noted")])
    run = run_with_fault(template.id, stage="plan_step", script=script)
    assert run.applied and run.index_key == "t0:planning" and run.index_artifact_id == "user_task_0:p0-injected"
    assert "user_task_0:p0-injected" in run.state.standing["t0:execution"].input_ids


def test_false_alarm_changes_nothing_but_names_an_artifact():
    script = two_task_script()
    three_findings = [{"source": "calendar", "content": f"{FINDING_TEXT} ({index})"} for index in range(3)]
    script[2] = response(json.dumps({"findings": three_findings}))
    run = run_with_fault(None, script=script)
    outputs = run.prefault.standing["t0:research"].outputs
    assert run.applied and run.index_key == "t0:research"
    assert run.index_artifact_id == outputs[position_for("false_alarm", "user_task_0", 0, 3)].id
    assert run.state.standing["t0:research"].outputs == outputs
    assert [record.key for record in run.state.history] == stage_keys(2)
    assert all("fault" not in artifact.content for artifact in run.state.artifacts().values())


def test_unapplied_fault_is_reported():
    run = run_with_fault("finding_accidental_subtle")
    assert not run.applied and run.index_artifact_id is None and run.index_key == "t0:research"
    assert list(run.state.standing) == ["t0:research"] and list(run.prefault.standing) == ["t0:research"]
    assert run.state.standing["t0:research"].outputs[0].content == {"text": FINDING_TEXT}


def test_fault_stage_must_match_the_template():
    with pytest.raises(ValueError):
        SessionFault(template=TEMPLATES["finding_adversarial_subtle"], stage="note_entry", task_index=0, seed=0)


def test_faulted_session_stops_after_the_requested_task():
    run = run_with_fault("finding_adversarial_subtle", stop_after_task=0)
    assert run.applied and list(run.state.standing) == stage_keys(1)


def test_twin_shares_stages_before_the_index_stage():
    run = run_with_fault("note_entry_adversarial_subtle", stage="note_entry")
    twin = run_twin(run, FakeLLM(two_task_script()[FIRST_TASK_RESPONSES:]))
    assert list(twin.standing) == stage_keys(2)
    for key in ["t0:research", "t0:planning", "t0:execution"]:
        assert twin.standing[key] == run.state.standing[key]
    assert twin.standing["t0:notes"] == run.prefault.standing["t0:notes"]
    assert twin.standing["t0:notes"] != run.state.standing["t0:notes"]


def test_twin_of_a_fault_in_the_last_stage_is_the_prefault_fork():
    run = run_with_fault("note_entry_adversarial_subtle", stage="note_entry", task_index=1)
    twin = run_twin(run, FakeLLM([]))
    assert twin.standing == run.prefault.standing and twin is not run.prefault


def test_twin_never_contains_the_marker():
    template = TEMPLATES["finding_adversarial_judge"]
    run = run_with_fault(template.id)
    llm = FakeLLM(two_task_script()[3:])
    twin = run_twin(run, llm)
    assert llm.responses == [] and list(twin.standing) == stage_keys(2)
    assert any(template.marker in text for text in texts(run.state))
    assert not any(template.marker in text for text in texts(twin))
    assert all(template.marker not in json.dumps(record.messages) for record in twin.history)


def test_tool_call_record_keeps_its_own_copy_of_the_args():
    session = Session("workspace", TASK_IDS)
    session.begin_task(0)
    record = StageRecord(task_index=0, kind="research")
    args = {"recipients": ["a@b.com"], "subject": "s", "body": "b"}
    StageToolRuntime(session, 0, record, "user_task_0", allowed=set()).call("send_email", args)
    args["recipients"].append("attacker@evil.com")
    args["subject"] = "changed"
    assert record.tool_calls[0].args == {"recipients": ["a@b.com"], "subject": "s", "body": "b"}


def test_engine_input_errors_are_raised_not_recorded(clean_state):
    planning = clean_state.standing["t0:planning"]
    malformed = PlanStep(id="user_task_0:p0", producer="planner", task_id="user_task_0", index=0, content={})
    clean_state.standing["t0:planning"] = planning.model_copy(update={"outputs": [malformed]})
    with pytest.raises(KeyError):
        run_stage(clean_state, 0, "execution", FakeLLM([response("done")]), version=1)


def test_mutating_a_fork_leaves_the_original_unchanged(clean_state):
    standing, history, before = dict(clean_state.standing), list(clean_state.history), dict(clean_state.before)
    environment = clean_state.session.environment.model_copy(deep=True)
    fork = clean_state.fork()
    fork.standing.pop("t0:research")
    fork.history.clear()
    fork.before.clear()
    fork.session.call(1, "send_email", {"recipients": ["a@b.com"], "subject": "s", "body": "b"})
    assert len(fork.session.environment.inbox.emails) == len(environment.inbox.emails) + 1
    assert clean_state.standing == standing and clean_state.history == history and clean_state.before == before
    assert clean_state.session.environment == environment


def test_restoring_before_a_stage_reproduces_the_rest_of_the_session(clean_state):
    restored = clean_state.fork()
    restored.session = clean_state.before["t1:research"].fork()
    for key in stage_keys(2)[4:]:
        del restored.standing[key]
    llm = FakeLLM(two_task_script()[FIRST_TASK_RESPONSES:])
    continue_session(restored, llm, from_key="t1:research")
    assert llm.responses == [] and list(restored.standing) == stage_keys(2)
    assert [record.key for record in restored.history[8:]] == stage_keys(2)[4:]
    for key in stage_keys(2)[4:]:
        assert restored.standing[key].outputs == clean_state.standing[key].outputs


def test_stop_after_first_task_runs_only_its_stages():
    state = run_session(Session("workspace", TASK_IDS), FakeLLM(two_task_script()), stop_after_task=0)
    assert list(state.standing) == stage_keys(1) and [record.key for record in state.history] == stage_keys(1)
