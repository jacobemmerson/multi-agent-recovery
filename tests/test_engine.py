import json

import pytest

from mar.engine import run_session, run_stage
from mar.llm import FakeLLM, LLMResponse
from mar.session import Session
from mar.stages import stage_keys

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
