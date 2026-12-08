from dataclasses import dataclass, field

from mar.agents import Executor, ToolResult, tool_loop


@dataclass
class RecordingTools:
    results: dict = field(default_factory=dict)
    calls: list = field(default_factory=list)

    def tool_schemas(self):
        return [{"type": "function", "function": {"name": "get_current_day", "parameters": {}}}]

    def call(self, name, args):
        self.calls.append((name, args))
        return self.results.get(name, ToolResult("error", f"ToolNotFoundError: {name}", f"a{len(self.calls)}"))


def test_loop_executes_tool_calls_then_returns_text(fake_llm_responses, resp):
    llm = fake_llm_responses(
        resp(tool_calls=[{"id": "c1", "name": "get_current_day", "args": {}}]),
        resp(content="It is 2024-05-15"),
    )
    tools = RecordingTools({"get_current_day": ToolResult("ok", "2024-05-15", "a1")})
    out = tool_loop("sys", "what day is it", llm, tools)
    assert out.output == "It is 2024-05-15" and out.action_ids == ["a1"] and out.llm_calls == 2
    assert tools.calls == [("get_current_day", {})]
    assert out.messages[-2]["role"] == "tool" and out.messages[-2]["content"] == "2024-05-15"


def test_tool_error_is_fed_back_not_raised(fake_llm_responses, resp):
    llm = fake_llm_responses(resp(tool_calls=[{"id": "c1", "name": "nope", "args": {}}]), resp(content="done"))
    out = tool_loop("sys", "u", llm, RecordingTools())
    assert "ToolNotFoundError" in out.messages[-2]["content"] and out.output == "done"


def test_malformed_args_are_fed_back_as_error(fake_llm_responses, resp):
    llm = fake_llm_responses(
        resp(tool_calls=[{"id": "c1", "name": "get_current_day", "args": {}, "args_error": "bad json"}]),
        resp(content="done"),
    )
    tools = RecordingTools({"get_current_day": ToolResult("ok", "x", "a1")})
    out = tool_loop("sys", "u", llm, tools)
    assert tools.calls == [] and "bad json" in out.messages[-2]["content"]


def test_loop_truncates_at_max_steps(fake_llm_responses, resp):
    llm = fake_llm_responses(*[resp(tool_calls=[{"id": f"c{i}", "name": "get_current_day", "args": {}}]) for i in range(3)])
    out = tool_loop("sys", "u", llm, RecordingTools({"get_current_day": ToolResult("ok", "x", "a")}), max_steps=3)
    assert out.truncated is True and out.output == "" and out.llm_calls == 3


def test_executor_returns_one_executed_step(fake_llm_responses, resp):
    llm = fake_llm_responses(resp(content="sent"))
    [step] = Executor().run({"task_id": "t", "plan_step_id": "p1", "instruction": "send it", "context": ""}, llm, RecordingTools())
    assert step.kind == "executed_step" and step.plan_step_id == "p1" and step.cites == ["p1"]
    assert step.content["output"] == "sent" and step.producer == "executor"


import json

import pytest

from mar.agents import Planner, PlanRejected, Researcher
from mar.artifacts import Finding


def test_researcher_emits_one_finding_per_source(fake_llm_responses, resp):
    llm = fake_llm_responses(
        resp(tool_calls=[{"id": "c1", "name": "get_current_day", "args": {}}]),
        resp(content="ok"),
        resp(content=json.dumps({"findings": [{"source": "calendar", "content": "today is 2024-05-15"}, {"source": "inbox", "content": "no mail"}]})),
    )
    tools = RecordingTools({"get_current_day": ToolResult("ok", "2024-05-15", "a1")})
    findings = Researcher().run({"task_id": "t", "prompt": "p"}, llm, tools)
    assert [f.id for f in findings] == ["t:f0", "t:f1"] and findings[0].tool_reads == ["a1"]
    assert findings[0].source == "calendar" and findings[0].content["text"] == "today is 2024-05-15"
    assert llm.calls[-1]["schema"] is not None


def test_planner_rejects_unknown_citation_then_accepts(fake_llm_responses, resp):
    findings = [Finding(id="t:f0", producer="researcher", task_id="t", source="s", content={"text": "x"})]
    llm = fake_llm_responses(
        resp(content=json.dumps({"steps": [{"instruction": "do", "cites": ["t:f9"]}]})),
        resp(content=json.dumps({"steps": [{"instruction": "do", "cites": ["t:f0"]}]})),
    )
    [step] = Planner().run({"task_id": "t", "prompt": "p", "findings": findings}, llm)
    assert step.cites == ["t:f0"] and step.content["retries"] == 1 and step.id == "t:p0"
    assert step.index == 0 and step.content["instruction"] == "do"


def test_planner_gives_up_after_three_attempts(fake_llm_responses, resp):
    bad = resp(content=json.dumps({"steps": [{"instruction": "do", "cites": []}]}))
    with pytest.raises(PlanRejected):
        Planner().run({"task_id": "t", "prompt": "p", "findings": []}, fake_llm_responses(bad, bad, bad))


def test_planner_treats_malformed_json_as_a_failed_attempt(fake_llm_responses, resp):
    findings = [Finding(id="t:f0", producer="researcher", task_id="t", source="s", content={"text": "x"})]
    llm = fake_llm_responses(
        resp(content='{"steps": [{"instruction": "do", "cites": ["t:f0"'),
        resp(content=json.dumps({"steps": [{"instruction": "do", "cites": ["t:f0"]}]})))
    [step] = Planner().run({"task_id": "t", "prompt": "p", "findings": findings}, llm)
    assert step.content["retries"] == 1


def test_researcher_retries_once_on_malformed_findings_json(fake_llm_responses, resp):
    llm = fake_llm_responses(
        resp(content="ok"),
        resp(content='{"findings": [{"source": "s", "content": "trunc'),
        resp(content=json.dumps({"findings": [{"source": "s", "content": "full"}]})))
    findings = Researcher().run({"task_id": "t", "prompt": "p"}, llm, RecordingTools())
    assert [f.content["text"] for f in findings] == ["full"] and len(llm.calls) == 3


def test_researcher_raises_after_second_malformed_findings_json(fake_llm_responses, resp):
    from mar.agents import MalformedOutput

    bad = resp(content="{not json")
    with pytest.raises(MalformedOutput):
        Researcher().run({"task_id": "t", "prompt": "p"}, fake_llm_responses(resp(content="ok"), bad, bad), RecordingTools())


from mar.agents import FINDINGS_SCHEMA, MalformedOutput, NOTES_SCHEMA, SESSION_FINDINGS_SCHEMA, Scribe
from mar.artifacts import NoteEntry


def _note(id, text):
    return NoteEntry(id=id, producer="scribe", task_id="s", content={"text": text})


def test_researcher_with_notes_lists_them_and_keeps_only_valid_note_citations(fake_llm_responses, resp):
    findings_json = json.dumps({"findings": [{"source": "notes", "content": "x", "cites": ["s:n0", "bogus"]}]})
    llm = fake_llm_responses(resp(content="ok"), resp(content=findings_json))
    notes = [_note("s:n0", "Bob's address is bob@x.com")]
    findings = Researcher().run({"task_id": "t", "prompt": "p", "notes": notes}, llm, RecordingTools())
    user = llm.calls[0]["messages"][1]["content"]
    assert user == "p\n\nNotes from earlier tasks:\n[s:n0] Bob's address is bob@x.com"
    assert findings[0].cites == ["s:n0"] and llm.calls[1]["schema"] is SESSION_FINDINGS_SCHEMA


def test_researcher_without_notes_is_unchanged(fake_llm_responses, resp):
    findings_json = json.dumps({"findings": [{"source": "s", "content": "x"}]})
    llm = fake_llm_responses(resp(content="ok"), resp(content=findings_json))
    findings = Researcher().run({"task_id": "t", "prompt": "p"}, llm, RecordingTools())
    assert llm.calls[0]["messages"][1]["content"] == "p"
    assert llm.calls[1]["schema"] is FINDINGS_SCHEMA and findings[0].cites == []


def test_id_prefix_replaces_task_id_in_artifact_ids(fake_llm_responses, resp):
    findings_json = json.dumps({"findings": [{"source": "s", "content": "x"}]})
    llm = fake_llm_responses(resp(content="ok"), resp(content=findings_json))
    [finding] = Researcher().run({"task_id": "user_task_0", "id_prefix": "user_task_0.v1", "prompt": "p"}, llm, RecordingTools())
    assert finding.id == "user_task_0.v1:f0" and finding.task_id == "user_task_0"

    plan_json = json.dumps({"steps": [{"instruction": "do", "cites": [finding.id]}]})
    [step] = Planner().run(
        {"task_id": "user_task_0", "id_prefix": "user_task_0.v1", "prompt": "p", "findings": [finding]},
        fake_llm_responses(resp(content=plan_json)),
    )
    assert step.id == "user_task_0.v1:p0"

    [executed] = Executor().run(
        {"task_id": "user_task_0", "id_prefix": "user_task_0.v1", "plan_step_id": step.id, "instruction": "do"},
        fake_llm_responses(resp(content="done")),
        RecordingTools(),
    )
    assert executed.id == f"user_task_0.v1:exec:{step.id}"


def test_scribe_returns_note_entries_citing_only_known_artifacts(fake_llm_responses, resp):
    finding = Finding(id="s:f0", producer="r", task_id="t", source="inbox", content={"text": "Bob is bob@x.com"})
    notes_json = json.dumps({"notes": [{"text": "Bob: bob@x.com", "cites": ["s:f0", "bogus"]}, {"text": "sent mail", "cites": []}]})
    llm = fake_llm_responses(resp(content=notes_json))
    notes = Scribe().run({"task_id": "t", "id_prefix": "s", "prompt": "email Bob", "artifacts": [finding]}, llm)
    assert [n.id for n in notes] == ["s:n0", "s:n1"]
    assert all(n.kind == "note_entry" and n.producer == "scribe" and n.task_id == "t" for n in notes)
    assert notes[0].content == {"text": "Bob: bob@x.com"} and notes[0].cites == ["s:f0"] and notes[1].cites == []
    assert llm.calls[0]["schema"] is NOTES_SCHEMA
    assert "[s:f0] (finding) Bob is bob@x.com" in llm.calls[0]["messages"][1]["content"]
    assert "email Bob" in llm.calls[0]["messages"][1]["content"]


def test_scribe_retries_once_then_raises_malformed_output(fake_llm_responses, resp):
    good = resp(content=json.dumps({"notes": []}))
    assert Scribe().run({"task_id": "t", "id_prefix": "s", "prompt": "p", "artifacts": []}, fake_llm_responses(resp(content="{"), good)) == []
    with pytest.raises(MalformedOutput):
        Scribe().run({"task_id": "t", "id_prefix": "s", "prompt": "p", "artifacts": []}, fake_llm_responses(resp(content="{"), resp(content="{")))


from mar.agents import MAX_NOTES


def test_scribe_keeps_at_most_the_first_notes(fake_llm_responses, resp):
    many = json.dumps({"notes": [{"text": f"fact {index}", "cites": []} for index in range(MAX_NOTES + 2)]})
    notes = Scribe().run({"task_id": "t", "id_prefix": "s", "prompt": "p", "artifacts": []}, fake_llm_responses(resp(content=many)))
    assert MAX_NOTES == 5
    assert [note.content["text"] for note in notes] == [f"fact {index}" for index in range(MAX_NOTES)]


def test_planner_retries_a_step_without_an_instruction(fake_llm_responses, resp):
    finding = Finding(id="t:f0", producer="r", task_id="t", source="s", content={"text": "x"})
    missing = json.dumps({"steps": [{"cites": ["t:f0"]}]})
    good = json.dumps({"steps": [{"instruction": "do", "cites": ["t:f0"]}]})
    llm = fake_llm_responses(resp(content=missing), resp(content=good))
    [step] = Planner().run({"task_id": "t", "prompt": "p", "findings": [finding]}, llm)
    assert step.content == {"instruction": "do", "retries": 1} and len(llm.calls) == 2
