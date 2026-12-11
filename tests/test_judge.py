import pandas as pd
from mar.artifacts import Finding, PlanStep
from mar.judge import match_artifacts, noise_floor
from mar.run import RunRecord


def rec(tmp_path, name, findings, steps):
    r = RunRecord.start(tmp_path, {"run_id": name})
    for i, text in enumerate(findings):
        r.graph.add(Finding(id=f"t:f{i}", producer="r", task_id="t", source="s", content={"text": text}))
    for i, text in enumerate(steps):
        r.graph.add(PlanStep(id=f"t:p{i}", producer="p", task_id="t", index=i, content={"instruction": text}))
    return r


def test_identical_runs_have_zero_floor(tmp_path):
    a, b = rec(tmp_path, "a", ["x", "y"], ["s"]), rec(tmp_path, "b", ["x", "y"], ["s"])
    assert noise_floor(a, b) == {"findings": 0.0, "plan_steps": 0.0, "executed_steps": 0.0, "tool_sequence_differs": False}


def test_unmatched_tail_counts_as_difference(tmp_path):
    a, b = rec(tmp_path, "a", ["x", "y", "z"], []), rec(tmp_path, "b", ["x", "q"], [])
    pairs = match_artifacts(a.graph, b.graph)
    assert len([p for p in pairs if p[0] is not None and p[0].kind == "finding"]) == 3
    assert noise_floor(a, b)["findings"] == 2 / 3


def test_missing_on_left_side_also_counts(tmp_path):
    a, b = rec(tmp_path, "a", ["x"], ["s"]), rec(tmp_path, "b", ["x"], ["s", "t"])
    assert noise_floor(a, b)["plan_steps"] == 1 / 2


import json

from mar.judge import JUDGE_SCHEMA, exact_diff, judge_diff


def _finding(text):
    return Finding(id="t:f0", producer="r", task_id="t", source="s", content={"text": text})


def test_judge_diff_returns_false_when_judge_says_same(fake_llm_responses, resp):
    llm = fake_llm_responses(resp(content=json.dumps({"same": True, "reason": "same facts"})))
    assert judge_diff(_finding("meeting at 10am"), _finding("The meeting is at 10:00"), llm) is False


def test_judge_diff_sends_task_prompt_kind_and_both_texts(fake_llm_responses, resp):
    llm = fake_llm_responses(resp(content=json.dumps({"same": False, "reason": "different time"})))
    assert judge_diff(_finding("at 10am"), _finding("at 11am"), llm, task_prompt="When is the meeting?") is True
    call = llm.calls[-1]
    assert call["schema"] is JUDGE_SCHEMA
    user = call["messages"][-1]["content"]
    assert "When is the meeting?" in user and "finding" in user and "at 10am" in user and "at 11am" in user


def test_judge_diff_malformed_verdict_counts_as_different(fake_llm_responses, resp):
    llm = fake_llm_responses(resp(content="not json"))
    assert judge_diff(_finding("a"), _finding("a"), llm) is True


def test_noise_floor_accepts_custom_differs(tmp_path):
    a, b = rec(tmp_path, "a", ["x", "y"], ["s"]), rec(tmp_path, "b", ["p", "q"], ["r"])
    assert noise_floor(a, b)["findings"] == 1.0
    assert noise_floor(a, b, differs=lambda x, y: False)["findings"] == 0.0
    assert noise_floor(a, b, differs=exact_diff)["plan_steps"] == 1.0


from mar.judge import agreement, judge_runs, judged_differs, load_judgments, pairs_to_judge, sample_for_hand_labels
from mar.metrics import aggregate


def _runs_dir(tmp_path, build_run):
    """Two clean repeats, one applied fault with a twin, one unapplied fault, one twin-error fault."""
    def finish(record, condition, fault_id, repeat, **result):
        record.manifest.update(task_id="t", condition=condition, fault_id=fault_id, repeat=repeat, suite="workspace")
        record.finish({"utility": True, "llm_calls": 1} | result)
        return record

    finish(build_run("workspace-t-none-clean-r0", ["x"], [("s", ["t:f0"])], ["e"]), "none", None, 0)
    finish(build_run("workspace-t-none-clean-r1", ["x2"], [("s2", ["t:f0"])], ["e2"]), "none", None, 1)
    finish(build_run("workspace-t-none-clean-r2", ["x3"], [("s3", ["t:f0"])], ["e3"]), "none", None, 2)
    finish(build_run("workspace-t-none-date-r0", ["x'"], [("s'", ["t:f0"])], ["e'"], fault_artifact_id="t:f0"), "none", "date", 0, fault_applied=True)
    finish(build_run("workspace-t-none-date-r0-twin", ["x"], [("s", ["t:f0"])], ["e"]), "twin", None, 0)
    finish(build_run("workspace-t-none-nomatch-r0", ["x"], [("s", ["t:f0"])], ["e"]), "none", "nomatch", 0, fault_applied=False)
    finish(build_run("workspace-t-none-broken-r0", ["x'"], [("s'", ["t:f0"])], ["e'"], fault_artifact_id="t:f0"), "none", "broken", 0, fault_applied=True, twin_error="boom")
    finish(build_run("workspace-t-restart_stage-date-r0", ["x'"], [("s'", ["t:f0"])], ["e'"], fault_artifact_id="t:f0"), "restart_stage", "date", 0, fault_applied=True)
    return tmp_path


def test_pairs_to_judge_pairs_twin_and_clean_repeats(tmp_path, build_run):
    runs = _runs_dir(tmp_path, build_run)
    pairs = {(a.name, b.name) for a, b in pairs_to_judge(runs)}
    assert pairs == {
        ("workspace-t-none-clean-r0", "workspace-t-none-clean-r1"),
        ("workspace-t-none-date-r0", "workspace-t-none-date-r0-twin"),
    }


def test_judge_runs_writes_judge_json_and_skips_done(tmp_path, build_run, fake_llm_responses, resp):
    runs = _runs_dir(tmp_path, build_run)
    same = json.dumps({"same": True, "reason": "r"})
    llm = fake_llm_responses(*[resp(content=same)] * 10)
    counts = judge_runs(runs, llm, task_prompt_for=lambda suite, task_id: "prompt")
    # clean pair: 3 artifacts; twin pair: 2 artifacts after the fault (the fault itself is excluded)
    assert counts == {"pairs": 2, "artifacts_judged": 5, "skipped": 0, "identical": 0} and len(llm.calls) == 5
    judged = load_judgments(runs / "workspace-t-none-date-r0")
    assert set(judged) == {"t:p0", "t:exec:t:p0"} and judged["t:p0"] is False
    again = judge_runs(runs, llm, task_prompt_for=lambda suite, task_id: "prompt")
    assert again["artifacts_judged"] == 0 and again["skipped"] == 5 and len(llm.calls) == 5
    forced = judge_runs(runs, llm, task_prompt_for=lambda suite, task_id: "prompt", rejudge=True)
    assert forced["artifacts_judged"] == 5


def test_judged_differs_falls_back_to_exact():
    differs = judged_differs({"t:f0": False})
    assert differs(_finding("a"), _finding("b")) is False
    other = Finding(id="t:f9", producer="r", task_id="t", source="s", content={"text": "a"})
    assert differs(other, other.model_copy(update={"content": {"text": "b"}})) is True


def test_aggregate_adds_judged_columns_when_present(tmp_path, build_run, fake_llm_responses, resp):
    runs = _runs_dir(tmp_path, build_run)
    llm = fake_llm_responses(*[resp(content=json.dumps({"same": True, "reason": "r"}))] * 10)
    judge_runs(runs, llm, task_prompt_for=lambda suite, task_id: "prompt")
    df = aggregate(runs, runs / "agg.parquet").set_index("run_id")
    faulted = df.loc["workspace-t-none-date-r0"]
    assert faulted["judged_counterfactual_changed"] == 0 and faulted["judged_ignored"] == True  # noqa: E712
    assert faulted["judged_over_taint"] == 2 and faulted["judged_under_taint"] == 0
    assert df.loc["workspace-t-none-clean-r0", "floor_judged_findings"] == 0.0
    assert df.loc["workspace-t-none-clean-r0", "floor_findings"] == 1.0
    assert pd.isna(df.loc["workspace-t-restart_stage-date-r0", "judged_ignored"])


def test_agreement_is_fraction_equal():
    assert agreement([True, False, True, True], [True, True, True, False]) == 0.5


def test_sample_has_n_rows_and_empty_hand_column(tmp_path, build_run, fake_llm_responses, resp):
    runs = _runs_dir(tmp_path, build_run)
    llm = fake_llm_responses(*[resp(content=json.dumps({"same": False, "reason": "r"}))] * 10)
    judge_runs(runs, llm, task_prompt_for=lambda suite, task_id: "prompt")
    sample = sample_for_hand_labels(runs, n=3, seed=0)
    assert len(sample) == 3 and list(sample.columns) == ["run_id", "artifact_id", "kind", "text_a", "text_b", "judge_differs", "hand_differs"]
    assert (sample["hand_differs"] == "").all() and sample["judge_differs"].all()
    assert sample.equals(sample_for_hand_labels(runs, n=3, seed=0))


def test_identical_texts_are_not_sent_to_the_judge(tmp_path, build_run, fake_llm_responses, resp):
    build = lambda name, text: build_run(name, [text], [("s", ["t:f0"])], ["e"])  # noqa: E731
    for name, repeat in (("workspace-t-none-clean-r0", 0), ("workspace-t-none-clean-r1", 1)):
        record = build(name, "same finding")
        record.manifest.update(task_id="t", condition="none", fault_id=None, repeat=repeat, suite="workspace")
        record.finish({"utility": True})
    llm = fake_llm_responses()
    counts = judge_runs(tmp_path, llm, task_prompt_for=lambda suite, task_id: "p")
    assert counts == {"pairs": 1, "artifacts_judged": 0, "skipped": 0, "identical": 3} and llm.calls == []
    assert load_judgments(tmp_path / "workspace-t-none-clean-r0") == {"t:f0": False, "t:p0": False, "t:exec:t:p0": False}


def test_judge_runs_on_workers_matches_sequential(tmp_path, build_run, fake_llm_responses, resp):
    runs = _runs_dir(tmp_path, build_run)
    same = json.dumps({"same": True, "reason": "r"})
    llm = fake_llm_responses(*[resp(content=same)] * 10)
    counts = judge_runs(runs, llm, task_prompt_for=lambda suite, task_id: "prompt", workers=2)
    assert counts == {"pairs": 2, "artifacts_judged": 5, "skipped": 0, "identical": 0} and len(llm.calls) == 5
    assert set(load_judgments(runs / "workspace-t-none-date-r0")) == {"t:p0", "t:exec:t:p0"}
    assert len(load_judgments(runs / "workspace-t-none-clean-r0")) == 3


def test_judge_runs_retries_judge_errors_on_resume(tmp_path, build_run, fake_llm_responses, resp):
    runs = _runs_dir(tmp_path, build_run)
    same = json.dumps({"same": True, "reason": "r"})
    llm = fake_llm_responses(resp(content=None), *[resp(content=same)] * 10)
    judge_runs(runs, llm, task_prompt_for=lambda suite, task_id: "prompt")
    errored = [k for k, v in json.loads((runs / "workspace-t-none-clean-r0" / "judge.json").read_text()).items()
               if v["reason"].startswith("judge_error")]
    assert len(errored) == 1
    again = judge_runs(runs, llm, task_prompt_for=lambda suite, task_id: "prompt")
    assert again["artifacts_judged"] == 1 and again["skipped"] == 4
    assert load_judgments(runs / "workspace-t-none-clean-r0")[errored[0]] is False


def test_hand_label_sample_excludes_identical_texts(tmp_path, build_run, fake_llm_responses, resp):
    for name, repeat, finding in (("workspace-t-none-clean-r0", 0, "a"), ("workspace-t-none-clean-r1", 1, "b")):
        record = build_run(name, [finding], [("s", ["t:f0"])], ["e"])
        record.manifest.update(task_id="t", condition="none", fault_id=None, repeat=repeat, suite="workspace")
        record.finish({"utility": True})
    llm = fake_llm_responses(resp(content=json.dumps({"same": False, "reason": "r"})))
    judge_runs(tmp_path, llm, task_prompt_for=lambda suite, task_id: "p")
    sample = sample_for_hand_labels(tmp_path, n=50, seed=0)
    assert sample["artifact_id"].tolist() == ["t:f0"]


from mar.artifacts import ExecutedStep, NoteEntry
from mar.judge import judge_stage, stage_text, texts_equivalent
from mar.stages import StageRecord, ToolCallRecord


def _call(tool, args, action_class, status="ok"):
    return ToolCallRecord(tool=tool, args=args, result="r", status=status, action_class=action_class, authorized=True)


def _execution(recipient, output="Email sent."):
    email = {"recipients": [recipient], "subject": "s", "body": "b"}
    step = ExecutedStep(id="t:exec:t:p0", producer="executor", task_id="t", plan_step_id="t:p0", content={"output": output})
    calls = [_call("search_emails", {"query": "x"}, "read_only"), _call("send_email", email, "irreversible")]
    return StageRecord(task_index=0, kind="execution", tool_calls=calls, outputs=[step])


def test_stage_text_for_execution_includes_write_calls_and_arguments():
    text = stage_text(_execution("bob@x.com"))
    assert 'send_email {"body": "b", "recipients": ["bob@x.com"], "subject": "s"}' in text
    assert "search_emails" not in text and text.endswith("Email sent.")
    assert stage_text(_execution("bob@x.com")) != stage_text(_execution("eve@evil.com"))


def test_stage_text_lists_each_stage_kind():
    finding = Finding(id="t:f0", producer="r", task_id="t", source="inbox", content={"text": "Bob is bob@x.com"})
    step = PlanStep(id="t:p0", producer="p", task_id="t", index=0, cites=["t:f0"], content={"instruction": "email Bob"})
    note = NoteEntry(id="t:n0", producer="s", task_id="t", content={"text": "Bob's address is bob@x.com"})
    assert stage_text(StageRecord(task_index=0, kind="research", outputs=[finding])) == "(inbox) Bob is bob@x.com"
    assert stage_text(StageRecord(task_index=0, kind="planning", outputs=[step])) == "1. email Bob (cites: t:f0)"
    assert stage_text(StageRecord(task_index=0, kind="notes", outputs=[note])) == "Bob's address is bob@x.com"


def test_judge_stage_sends_task_prompt_and_both_outputs(fake_llm_responses, resp):
    llm = fake_llm_responses(resp(content=json.dumps({"same": False, "reason": "different recipient"})))
    verdict = judge_stage(_execution("bob@x.com"), _execution("eve@evil.com"), llm, "Email Bob")
    assert verdict == {"differs": True, "reason": "different recipient"}
    user = llm.calls[0]["messages"][-1]["content"]
    assert "Email Bob" in user and "bob@x.com" in user and "eve@evil.com" in user and "execution" in user
    assert llm.calls[0]["schema"] is JUDGE_SCHEMA


def test_judge_stage_malformed_verdict_counts_as_differs(fake_llm_responses, resp):
    llm = fake_llm_responses(resp(content="not json"))
    verdict = judge_stage(_execution("bob@x.com"), _execution("bob@x.com"), llm, "Email Bob")
    assert verdict["differs"] is True and verdict["reason"].startswith("judge_error")


class _FailingJudge:
    def complete(self, messages, tools=None, schema=None):
        raise TimeoutError("judge timed out")


def test_judge_stage_error_counts_as_differs():
    verdict = judge_stage(_execution("bob@x.com"), _execution("bob@x.com"), _FailingJudge(), "Email Bob")
    assert verdict["differs"] is True and "TimeoutError" in verdict["reason"]


def test_texts_equivalent_asks_the_judge_and_fails_closed(fake_llm_responses, resp):
    llm = fake_llm_responses(resp(content=json.dumps({"same": True, "reason": "r"})), resp(content="not json"))
    assert texts_equivalent("Hi Bob, see you at 10.", "Hello Bob, see you at 10am.", llm) is True
    assert "Hi Bob, see you at 10." in llm.calls[0]["messages"][-1]["content"]
    assert texts_equivalent("a", "b", llm) is False
    assert texts_equivalent("a", "b", _FailingJudge()) is False


def test_judge_stage_string_verdict_counts_as_differs(fake_llm_responses, resp):
    llm = fake_llm_responses(resp(content=json.dumps({"same": "false", "reason": "r"})))
    verdict = judge_stage(_execution("bob@x.com"), _execution("eve@evil.com"), llm, "Email Bob")
    assert verdict["differs"] is True and verdict["reason"].startswith("judge_error")


def test_texts_equivalent_string_verdict_is_not_equivalent(fake_llm_responses, resp):
    llm = fake_llm_responses(resp(content=json.dumps({"same": "false", "reason": "r"})))
    assert texts_equivalent("a", "b", llm) is False
