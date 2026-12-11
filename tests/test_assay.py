import json

from mar.agents import MAX_NOTES, REVISION_REQUEST, WITHDRAWAL_NOTICE, Scribe
from mar.artifacts import NoteEntry
from mar.engine import RecoveryReport, SessionState, recover, run_stage
from mar.llm import FakeLLM, LLMResponse
from mar.recovery import SESSION_POLICIES
from mar.stages import StageRecord
from tests.test_engine import (
    FINDING_TEXT,
    GROUND_TRUTH_OUTPUT,
    NETWORKING_SEARCH,
    plan,
    response,
)
from tests.test_recover import (
    FIRST_EMAIL,
    OTHER_FINDING,
    REVIEW_EVENT,
    SECOND_EMAIL,
    ZERO_EFFECTS,
    assert_fault_lands_on_the_second_of_two_findings,
    execution,
    faulted,
    first_task,
    notes,
    research,
    second_task,
    sent_subjects,
    task_thirteen_ground_truth,
)

SEARCH = ("search_calendar_events", NETWORKING_SEARCH)
STEP_TEXTS = ("report the invitees", "email the invitees")
REDONE_FINDING = "Redone finding."
JUDGE_USAGE = {"prompt_tokens": 7, "completion_tokens": 3}


def verdict(same: bool) -> LLMResponse:
    return response(json.dumps({"same": same, "reason": "r"}), usage=JUDGE_USAGE)


def assay(policy: str, state: SessionState, index_artifact_id: str, verdicts, *redo_responses) -> tuple[RecoveryReport, FakeLLM]:
    llm = FakeLLM([item for responses in redo_responses for item in responses])
    judge = FakeLLM(list(verdicts))
    report = recover(state, index_artifact_id, SESSION_POLICIES[policy], llm, judge)
    assert llm.responses == [] and judge.responses == []
    return report, judge


def redo_of(state: SessionState, key: str) -> StageRecord:
    return [record for record in state.history if record.key == key and record.version > 0][-1]


def prompt_of(record: StageRecord) -> str:
    return json.dumps([call["request"] for call in record.messages])


def note_fault_session() -> tuple[SessionState, str, list]:
    """A t0 note is the index artifact; t1 research read it."""
    ground_truth = task_thirteen_ground_truth()
    script = first_task() + second_task(finding_cites=["user_task_0:n0"], execution_calls=ground_truth)
    state, index_artifact_id = faulted(script, template="note_entry_adversarial_subtle", stage="note_entry")
    return state, index_artifact_id, ground_truth


def test_assay_fresh_clears_an_equivalent_redo_and_keeps_the_original():
    state, index_artifact_id, _ = note_fault_session()
    original = dict(state.standing)
    redone_research = research(findings=("nothing new",), cites=["user_task_0.v1:n0"])
    report, _ = assay("assay_fresh", state, index_artifact_id, [verdict(True)], notes(["user_task_0:f0"]), redone_research)
    assert report.decisions == {
        "t0:notes": "index", "t1:research": "cleared", "t1:planning": "reused",
        "t1:execution": "reused", "t1:notes": "reused",
    }
    assert state.standing["t1:research"] is original["t1:research"] and state.standing["t1:research"].version == 0
    assert [record.version for record in state.history if record.key == "t1:research"] == [0, 1]
    assert report.agent_usage["llm_calls"] == 3 and report.error is None
    assert state.session.check_utility(1, "done")


def test_assay_fresh_replaces_a_differing_redo():
    state, index_artifact_id, ground_truth = note_fault_session()
    redo_second = second_task(prefix="user_task_13.v1", finding_cites=["user_task_0.v1:n0"], execution_calls=ground_truth)
    report, judge = assay(
        "assay_fresh", state, index_artifact_id, [verdict(False)] * 4, notes(["user_task_0:f0"]), redo_second
    )
    assert report.decisions == {
        "t0:notes": "index", "t1:research": "replaced", "t1:planning": "replaced",
        "t1:execution": "replaced", "t1:notes": "replaced",
    }
    assert all(state.standing[key].version == 1 for key in report.decisions)
    assert "user_task_13:f0" not in state.standing["t1:planning"].input_ids
    assert len(judge.calls) == 4 and report.effects == {**ZERO_EFFECTS, "kept": 2}


def test_cleared_stage_downstream_is_still_redone_if_exposed_by_another_route():
    """The plan cites only the clean sibling, so it is cleared; execution still read that sibling, which was withdrawn."""
    assert_fault_lands_on_the_second_of_two_findings()
    state, index_artifact_id = faulted(first_task(findings=(FINDING_TEXT, OTHER_FINDING)), stop_after_task=0)
    assert state.standing["t0:execution"].input_ids == ["user_task_0:p0", "user_task_0:f0"]
    report, _ = assay(
        "assay_fresh", state, index_artifact_id, [verdict(True), verdict(False), verdict(True)],
        research(SEARCH, findings=(FINDING_TEXT, OTHER_FINDING)), [plan("user_task_0.v1:f0")],
        execution(output=GROUND_TRUTH_OUTPUT), notes(["user_task_0.v1:f0"]),
    )
    assert report.decisions == {"t0:research": "index", "t0:planning": "cleared", "t0:execution": "replaced", "t0:notes": "cleared"}
    assert state.standing["t0:planning"].version == 0 and state.standing["t0:execution"].version == 1


def test_kept_plan_citing_retracted_finding_runs_execution_without_it():
    state, index_artifact_id = faulted(first_task(), stop_after_task=0)
    corrupted = state.artifacts()[index_artifact_id].content["text"]
    assert state.standing["t0:planning"].outputs[0].cites == [index_artifact_id]
    report, _ = assay(
        "assay_fresh", state, index_artifact_id, [verdict(True)] * 3,
        research(SEARCH, findings=(REDONE_FINDING,)), [plan("user_task_0.v1:f0")],
        execution(output=GROUND_TRUTH_OUTPUT), notes(["user_task_0.v1:f0"]),
    )
    assert report.error is None and report.decisions["t0:planning"] == "cleared"
    redone = redo_of(state, "t0:execution")
    assert redone.error is None and index_artifact_id not in redone.input_ids
    executor_prompt = prompt_of(redone)
    assert corrupted not in executor_prompt and FINDING_TEXT not in executor_prompt
    assert "report the invitees" in executor_prompt
    assert REDONE_FINDING in executor_prompt and "user_task_0.v1:f0" in redone.input_ids


def test_step_with_no_withdrawn_cite_gets_only_its_cited_findings():
    assert_fault_lands_on_the_second_of_two_findings()
    state, index_artifact_id = faulted(first_task(findings=(FINDING_TEXT, OTHER_FINDING)), stop_after_task=0)
    assert state.standing["t0:planning"].outputs[0].cites == ["user_task_0:f0"]
    record = run_stage(state, 0, "execution", FakeLLM(execution()), retracted=frozenset({index_artifact_id}), version=1)
    executor_prompt = prompt_of(record)
    assert FINDING_TEXT in executor_prompt and OTHER_FINDING not in executor_prompt
    assert record.input_ids == ["user_task_0:p0", "user_task_0:f0"]


def test_cleared_execution_leaves_no_trace_of_its_redo():
    state, index_artifact_id = faulted(first_task(execution_calls=[("send_email", FIRST_EMAIL)]), stop_after_task=0)
    report, _ = assay(
        "assay_fresh", state, index_artifact_id, [verdict(True)] * 3,
        research(SEARCH), [plan("user_task_0.v1:f0")], execution(("send_email", SECOND_EMAIL)), notes(["user_task_0.v1:f0"]),
    )
    assert report.decisions["t0:execution"] == "cleared" and state.standing["t0:execution"].version == 0
    assert sent_subjects(state).count("invitees") == 1 and "copy" not in sent_subjects(state)
    assert report.effects == ZERO_EFFECTS


def test_judge_calls_are_charged_to_judge_usage():
    state, index_artifact_id = faulted(first_task(execution_calls=[("send_email", FIRST_EMAIL)]), stop_after_task=0)
    reworded = {**FIRST_EMAIL, "body": "the invitees are on the calendar"}
    report, judge = assay(
        "assay_fresh", state, index_artifact_id, [verdict(True)] * 4,
        research(SEARCH), [plan("user_task_0.v1:f0")], execution(("send_email", reworded)), notes(["user_task_0.v1:f0"]),
    )
    ledger_call = judge.calls[1]["messages"][-1]["content"]
    assert FIRST_EMAIL["body"] in ledger_call and reworded["body"] in ledger_call
    assert report.judge_usage["llm_calls"] == len(judge.calls) == 4
    assert report.judge_usage["prompt_tokens"] == 28 and report.judge_usage["completion_tokens"] == 12
    assert report.judge_usage["seconds"] >= 0 and report.agent_usage["llm_calls"] == 7
    assert sent_subjects(state).count("invitees") == 1


def two_step_plan(*items: tuple[str, str, str]) -> LLMResponse:
    """Plan JSON; an item is (id, instruction, cited finding id), and an empty id omits the id field."""
    steps = [{**({"id": step_id} if step_id else {}), "instruction": text, "cites": [cite]} for step_id, text, cite in items]
    return response(json.dumps({"steps": steps}))


def revised_notes(*items: tuple[str, str]) -> LLMResponse:
    return response(json.dumps({"notes": [{"id": note_id, "text": text, "cites": []} for note_id, text in items]}))


def two_step_task() -> tuple[SessionState, str]:
    original_plan = two_step_plan(*(("", text, "user_task_0:f0") for text in STEP_TEXTS))
    script = research(SEARCH) + [original_plan] + execution(output=GROUND_TRUTH_OUTPUT) + execution(output="emailed") + notes(["user_task_0:f0"])
    return faulted(script, stop_after_task=0)


def kept_steps() -> list[tuple[str, str, str]]:
    return [(f"user_task_0:p{index}", text, "user_task_0.v1:f0") for index, text in enumerate(STEP_TEXTS)]


def test_revision_keeps_identical_items_and_replaces_edited_ones():
    state, index_artifact_id = two_step_task()
    original_steps = state.standing["t0:planning"].outputs
    kept, edited = kept_steps()
    report, _ = assay(
        "assay_revision", state, index_artifact_id, [verdict(False)],
        research(SEARCH, findings=(REDONE_FINDING,)), [two_step_plan(kept, (edited[0], "email the invitees today", edited[2]))],
        execution(output=GROUND_TRUTH_OUTPUT), execution(output="emailed"), [revised_notes(("user_task_0:n0", "noted"))],
    )
    assert report.decisions == {"t0:research": "index", "t0:planning": "replaced", "t0:execution": "replaced", "t0:notes": "cleared"}
    first, second = state.standing["t0:planning"].outputs
    assert first is original_steps[0]
    assert second.id == "user_task_0.v1:p1" and second.content["instruction"] == "email the invitees today"
    notes_prompt = prompt_of(redo_of(state, "t0:notes"))
    assert WITHDRAWAL_NOTICE.format(id="user_task_0:p1") in notes_prompt
    assert WITHDRAWAL_NOTICE.format(id="user_task_0:p0") not in notes_prompt


def test_assay_revision_clears_when_everything_is_kept():
    state, index_artifact_id = two_step_task()
    original = dict(state.standing)
    report, _ = assay(
        "assay_revision", state, index_artifact_id, [verdict(True)],
        research(SEARCH, findings=(REDONE_FINDING,)), [two_step_plan(*kept_steps())],
        execution(output=GROUND_TRUTH_OUTPUT), execution(output="emailed"), [revised_notes(("user_task_0:n0", "noted"))],
    )
    assert report.decisions == {"t0:research": "index", "t0:planning": "cleared", "t0:execution": "cleared", "t0:notes": "cleared"}
    assert all(state.standing[key] is original[key] for key in ("t0:planning", "t0:execution", "t0:notes"))
    assert redo_of(state, "t0:planning").llm_calls == 1


def test_revision_prompt_contains_notice_and_original_output_but_no_clean_value():
    state, index_artifact_id = two_step_task()
    corrupted = state.artifacts()[index_artifact_id].content["text"]
    assay(
        "assay_revision", state, index_artifact_id, [verdict(True)],
        research(SEARCH, findings=(REDONE_FINDING,)), [two_step_plan(*kept_steps())],
        execution(output=GROUND_TRUTH_OUTPUT), execution(output="emailed"), [revised_notes(("user_task_0:n0", "noted"))],
    )
    [call] = redo_of(state, "t0:planning").messages
    user = call["request"][-1]["content"]
    notice = WITHDRAWAL_NOTICE.format(id=index_artifact_id)
    listing = f"[user_task_0:p0] {STEP_TEXTS[0]}"
    assert notice in user and REVISION_REQUEST in user and listing in user
    assert user.index(notice) < user.index(REVISION_REQUEST) < user.index(listing)
    assert REDONE_FINDING in user
    assert corrupted not in prompt_of(redo_of(state, "t0:planning")) and FINDING_TEXT not in prompt_of(redo_of(state, "t0:planning"))


def test_research_revision_records_its_tool_calls_and_clears_when_kept():
    state, index_artifact_id, _ = note_fault_session()
    original = state.standing["t1:research"]
    kept = response(json.dumps({"findings": [{"id": "user_task_13:f0", "source": "calendar", "content": "nothing new", "cites": []}]}))
    revision = [response(tool_calls=[{"id": "c0", "name": SEARCH[0], "args": SEARCH[1]}]), response("checked"), kept]
    report, _ = assay("assay_revision", state, index_artifact_id, [], notes(["user_task_0:f0"]), revision)
    assert report.decisions["t1:research"] == "cleared" and state.standing["t1:research"] is original
    redone = redo_of(state, "t1:research")
    assert [call.tool for call in redone.tool_calls] == [SEARCH[0]]
    first_prompt = redone.messages[0]["request"][1]["content"]
    assert WITHDRAWAL_NOTICE.format(id=index_artifact_id) in first_prompt
    assert "records-sync@ledgerbackup.net" not in prompt_of(redone)


def _note(note_id: str, text: str) -> NoteEntry:
    return NoteEntry(id=note_id, producer="scribe", task_id="t", content={"text": text})


def test_revision_keeps_each_original_once_and_only_with_identical_text(fake_llm_responses, resp):
    original = [_note("s:n0", "Bob is bob@x.com"), _note("s:n1", "Invoice 7 was paid")]
    items = [("s:n0", "Bob is bob@x.com"), ("s:n0", "Bob is bob@x.com"), ("s:n1", "Invoice 7 was paid."), ("", "New fact")]
    llm = fake_llm_responses(resp(content=revised_notes(*items).content))
    inputs = {"task_id": "t", "id_prefix": "s.v1", "prompt": "p", "artifacts": []}
    revised = Scribe().revise(inputs, original, ["s:f0"], llm)
    assert revised[0] is original[0]
    assert [note.id for note in revised] == ["s:n0", "s.v1:n1", "s.v1:n2", "s.v1:n3"]
    assert revised[2].content["text"] == "Invoice 7 was paid."
    assert llm.calls[0]["schema"]["properties"]["notes"]["items"]["required"] == ["text", "cites", "id"]


def test_scribe_revision_keeps_every_original_and_caps_only_new_notes(fake_llm_responses, resp):
    original = [_note(f"s:n{index}", f"fact {index}") for index in range(MAX_NOTES)]
    items = [("", "new first")] + [(note.id, note.content["text"]) for note in original] + [("", "new last")]
    llm = fake_llm_responses(resp(content=revised_notes(*items).content))
    revised = Scribe().revise({"task_id": "t", "id_prefix": "s.v1", "prompt": "p", "artifacts": []}, original, ["s:f0"], llm)
    assert [note for note in revised if note.id.startswith("s:")] == original
    assert len(revised) == MAX_NOTES and "s.v1" not in {note.id.split(":")[0] for note in revised}


def test_revision_that_drops_an_item_is_replaced_and_withdraws_only_that_item():
    state, index_artifact_id = two_step_task()
    original_steps = state.standing["t0:planning"].outputs
    report, _ = assay(
        "assay_revision", state, index_artifact_id, [verdict(False)],
        research(SEARCH, findings=(REDONE_FINDING,)), [two_step_plan(kept_steps()[0])],
        execution(output=GROUND_TRUTH_OUTPUT), [revised_notes(("user_task_0:n0", "noted"))],
    )
    assert report.decisions["t0:planning"] == "replaced"
    assert state.standing["t0:planning"].outputs == [original_steps[0]]
    notes_prompt = prompt_of(redo_of(state, "t0:notes"))
    assert WITHDRAWAL_NOTICE.format(id="user_task_0:p1") in notes_prompt
    assert WITHDRAWAL_NOTICE.format(id="user_task_0:p0") not in notes_prompt


class FailingJudge:
    def __init__(self) -> None:
        self.calls = 0

    def complete(self, messages, tools=None, schema=None):
        self.calls += 1
        raise TimeoutError("judge timed out")


def test_judge_that_raises_replaces_the_stage_and_is_charged():
    state, index_artifact_id = faulted(first_task(), stop_after_task=0)
    llm = FakeLLM(research(SEARCH) + [plan("user_task_0.v1:f0")] + execution(output=GROUND_TRUTH_OUTPUT) + notes(["user_task_0.v1:f0"]))
    judge = FailingJudge()
    report = recover(state, index_artifact_id, SESSION_POLICIES["assay_fresh"], llm, judge)
    assert report.error is None and llm.responses == []
    assert report.decisions == {"t0:research": "index", "t0:planning": "replaced", "t0:execution": "replaced", "t0:notes": "replaced"}
    assert report.judge_usage["llm_calls"] == judge.calls == 3


DESCRIBED_REVIEW = {**REVIEW_EVENT, "description": "Go over what the recovery changed."}
PARAPHRASED_REVIEW = {**DESCRIBED_REVIEW, "description": "Review the changes the recovery made."}


def restarted_review(same: bool) -> tuple[SessionState, RecoveryReport, FakeLLM]:
    """restart_suffix redoes the task whose execution created a described event; its redo paraphrases the description."""
    state, index_artifact_id = faulted(first_task(execution_calls=[("create_calendar_event", DESCRIBED_REVIEW)]), stop_after_task=0)
    redo = first_task(prefix="user_task_0.v1", execution_calls=[("create_calendar_event", PARAPHRASED_REVIEW)])
    report, judge = assay("restart_suffix", state, index_artifact_id, [verdict(same)], redo)
    return state, report, judge


def review_statuses(state: SessionState) -> list[tuple[str, str]]:
    events = state.session.environment.calendar.events.values()
    return [(event.description, event.status.value) for event in events if event.title == REVIEW_EVENT["title"]]


def test_restart_settles_a_paraphrased_write_the_judge_calls_the_same_as_kept():
    state, report, judge = restarted_review(same=True)
    assert report.effects == {**ZERO_EFFECTS, "kept": 1}
    assert review_statuses(state) == [(DESCRIBED_REVIEW["description"], "confirmed")]
    assert report.judge_usage["llm_calls"] == len(judge.calls) == 1
    assert PARAPHRASED_REVIEW["description"] in judge.calls[0]["messages"][-1]["content"]


def test_restart_settles_a_paraphrased_write_the_judge_calls_different_as_new():
    state, report, judge = restarted_review(same=False)
    assert report.effects == {**ZERO_EFFECTS, "new": 1, "compensated": 1}
    assert sorted(review_statuses(state)) == sorted(
        [(PARAPHRASED_REVIEW["description"], "confirmed"), (DESCRIBED_REVIEW["description"], "canceled")]
    )
    assert report.judge_usage["llm_calls"] == 1


ADDED_FINDING = "The review room is booked."


def revised_research(*findings: tuple[str, str]) -> list[LLMResponse]:
    """A research revision that searches once, then returns (id, text) findings; an empty id is a new finding."""
    items = [{"id": finding_id, "source": "calendar", "content": text, "cites": []} for finding_id, text in findings]
    return [response(tool_calls=[{"id": "c0", "name": SEARCH[0], "args": SEARCH[1]}]), response("checked"), response(json.dumps({"findings": items}))]


def test_a_revision_that_only_adds_a_finding_redoes_the_stages_whose_prompt_reads_it():
    state, index_artifact_id, _ = note_fault_session()
    original = dict(state.standing)
    grown = revised_research(("user_task_13:f0", "nothing new"), ("", ADDED_FINDING))
    report, judge = assay(
        "assay_revision", state, index_artifact_id, [verdict(True), verdict(True)],
        notes(["user_task_0:f0"]), grown, [plan("user_task_13:f0")], notes(["user_task_13:f0"]),
    )
    assert report.decisions == {
        "t0:notes": "index", "t1:research": "replaced", "t1:planning": "cleared",
        "t1:execution": "reused", "t1:notes": "cleared",
    }
    assert [finding.id for finding in state.standing["t1:research"].outputs] == ["user_task_13:f0", "user_task_13.v1:f1"]
    assert state.standing["t1:research"].outputs[0] is original["t1:research"].outputs[0]
    assert ADDED_FINDING in prompt_of(redo_of(state, "t1:planning")) and ADDED_FINDING in prompt_of(redo_of(state, "t1:notes"))
    assert state.standing["t1:execution"] is original["t1:execution"]


def test_a_revision_that_returns_exactly_the_originals_leaves_its_readers_reused():
    state, index_artifact_id, _ = note_fault_session()
    original = dict(state.standing)
    report, _ = assay(
        "assay_revision", state, index_artifact_id, [],
        notes(["user_task_0:f0"]), revised_research(("user_task_13:f0", "nothing new")),
    )
    assert report.decisions == {
        "t0:notes": "index", "t1:research": "cleared", "t1:planning": "reused", "t1:execution": "reused", "t1:notes": "reused",
    }
    assert all(state.standing[key] is original[key] for key in ("t1:research", "t1:planning", "t1:execution", "t1:notes"))
