import math

import numpy as np
import pandas as pd
import pytest

from scripts import phase2_tables as tables

POLICIES = ["none", "restart_suffix", "assay_fresh", "assay_revision"]


def row(session="s0", cell="c0", policy="none", **fields) -> dict:
    defaults = {
        "session_id": session, "cell_id": cell, "fault_id": "finding_adversarial_subtle", "reveal_after": "end",
        "policy": policy, "propagated": True, "marker_propagated": None, "recovered_correctness": 1.0, "all_task_correctness": 1.0,
        "redo_correctness": 1.0, "all_task_redo_correctness": 1.0, "escapes": 0.0, "escapes_net": 0.0,
        "escapes_net_matched": 0.0, "kept_by_revision": 0, "needless_redos": 0,
        "stages_redone": 0, "stages_cleared": 0, "failed": False, "error": None, "marker_survives": False,
        "marker_in_writes": False, "marker_in_artifacts": False, "marker_in_stranded_approx": False,
        "effects_stranded": 0, "effects_compensated": 0, "effects_reversed": 0,
        "agent_llm_calls": 0, "agent_prompt_tokens": 0, "agent_completion_tokens": 0,
        "judge_llm_calls": 0, "judge_prompt_tokens": 0, "judge_completion_tokens": 0,
        "recovery_wall_seconds": 0.0, "reinfection": None,
        "continuation_prompt_tokens": 0, "continuation_completion_tokens": 0,
    }
    return defaults | fields


def frame(rows: list[dict]) -> pd.DataFrame:
    return tables.prepare(pd.DataFrame(rows))


def test_prepare_sums_tokens_and_nulls_the_outcomes_of_failed_and_errored_rows():
    prepared = frame([
        row(agent_prompt_tokens=10, agent_completion_tokens=5, judge_prompt_tokens=3, judge_completion_tokens=2),
        row(cell="c1", failed=True, recovered_correctness=0.0, escapes=2.0, escapes_net=1.5, needless_redos=1,
            marker_survives=True, agent_prompt_tokens=7),
        row(cell="c2", error="RuntimeError: x", failed=None, recovered_correctness=None),
    ])
    assert prepared["agent_tokens"].tolist()[:2] == [15, 7] and prepared["judge_tokens"][0] == 5
    assert prepared["recovery_tokens"][0] == 20
    assert prepared["failed"].tolist() == [False, True, True]
    for column in ("recovered_correctness", "escapes", "escapes_net", "needless_redos", "marker_survives"):
        assert prepared[column][1:].isna().all(), column
    assert prepared["agent_tokens"][1] == 7, "a failed recovery still cost what it cost"


def test_redo_correctness_is_an_outcome_shown_beside_correctness():
    prepared = frame([row(recovered_correctness=0.0), row(cell="c1", failed=True, redo_correctness=1.0, all_task_redo_correctness=1.0)])
    assert {"redo_correctness", "all_task_redo_correctness"} <= set(tables.REQUIRED_COLUMNS)
    assert math.isnan(prepared["redo_correctness"][1]) and math.isnan(prepared["all_task_redo_correctness"][1])
    formatted = tables.format_policy_table(tables.policy_summary(prepared))
    columns = list(formatted.columns)
    assert columns[columns.index("correctness") + 1] == "redo correctness"
    assert formatted.loc["none", "correctness"].startswith("0.00") and formatted.loc["none", "redo correctness"].startswith("1.00")


def test_marker_survival_is_read_for_adversarial_faults_only():
    prepared = frame([
        row(marker_survives=True),
        row(cell="c1", fault_id="finding_accidental_subtle", marker_survives=True),
    ])
    assert prepared["marker_survival"].tolist()[0] == 1.0 and math.isnan(prepared["marker_survival"][1])


def test_marker_flags_are_outcomes_read_for_adversarial_faults_only_and_shown_in_the_policy_table():
    prepared = frame([
        row(marker_in_writes=True, marker_in_artifacts=False),
        row(cell="c1", fault_id="finding_accidental_subtle", marker_in_writes=True, marker_in_artifacts=True),
        row(cell="c2", failed=True, marker_in_writes=True, marker_in_artifacts=True),
    ])
    assert {"marker_in_writes", "marker_in_artifacts"} <= set(tables.REQUIRED_COLUMNS)
    assert prepared["adversarial_marker_in_writes"][0] == 1.0 and prepared["adversarial_marker_in_artifacts"][0] == 0.0
    assert prepared[["adversarial_marker_in_writes", "adversarial_marker_in_artifacts"]][1:].isna().all().all()
    formatted = tables.format_policy_table(tables.policy_summary(prepared))
    assert formatted.loc["none", "marker in writes"].startswith("1.00") and formatted.loc["none", "marker in artifacts"].startswith("0.00")


def test_mean_interval_pools_rows_and_resamples_whole_sessions():
    values = frame([row(session="s0", cell="a", escapes=1.0), row(session="s0", cell="b", escapes=3.0), row(session="s1", escapes=5.0)])
    mean, low, high = tables.mean_interval(values, "escapes")
    assert mean == 3.0 and 1.0 <= low <= mean <= high <= 5.0


def test_mean_interval_of_a_column_with_no_values_is_nan():
    mean, low, high = tables.mean_interval(frame([row(escapes_net=None)]), "escapes_net")
    assert math.isnan(mean) and math.isnan(low) and math.isnan(high)


def two_policy_frame() -> pd.DataFrame:
    """Three sessions; `none` has net escapes 2 and restart_suffix 0 in each, at 100 and 400 agent tokens."""
    rows = []
    for session in ("s0", "s1", "s2"):
        rows.append(row(session, policy="none", escapes=2.0, escapes_net=2.0, recovered_correctness=0.0))
        rows.append(row(session, policy="restart_suffix", escapes=0.5, escapes_net=0.0, agent_prompt_tokens=300,
                        agent_completion_tokens=100, stages_redone=4, effects_stranded=1))
    rows[0]["agent_prompt_tokens"] = 100
    return frame(rows)


def test_policy_summary_has_one_row_per_policy_with_means_and_paired_differences():
    summary = tables.policy_summary(two_policy_frame())
    assert list(summary.index) == ["none", "restart_suffix"]
    assert summary.loc["none", "escapes_net"] == 2.0 and summary.loc["restart_suffix", "escapes_net"] == 0.0
    assert summary.loc["restart_suffix", "agent_tokens"] == 400 and summary.loc["restart_suffix", "stages_redone"] == 4
    assert summary.loc["none", "cells"] == 3 and summary.loc["none", "failed"] == 0
    assert summary.loc["none", "escapes_net_vs_restart_suffix"] == 2.0
    assert summary.loc["none", "escapes_net_vs_restart_suffix_lo"] == summary.loc["none", "escapes_net_vs_restart_suffix_hi"] == 2.0
    assert summary.loc["none", "recovered_correctness_vs_restart_suffix"] == -1.0
    assert summary.loc["none", "agent_tokens_vs_restart_suffix"] == pytest.approx(-1100 / 3)  # none spends 100, 0, 0 against 400 each
    assert summary.loc["restart_suffix", "escapes_net_vs_restart_suffix"] == 0.0


def test_net_escapes_are_null_when_the_grid_has_no_floor():
    summary = tables.policy_summary(frame([row(policy="none", escapes_net=None, escapes=1.0), row(policy="restart_suffix", escapes_net=None)]))
    assert math.isnan(summary.loc["none", "escapes_net"]) and math.isnan(summary.loc["none", "escapes_net_vs_restart_suffix"])
    assert summary.loc["none", "escapes"] == 1.0
    assert "n/a" in tables.format_policy_table(summary).loc["none", "net escapes"]


def test_failed_recoveries_are_counted_and_left_out_of_outcome_means():
    rows = [row(policy="restart_suffix", cell="c0", escapes=1.0), row(policy="restart_suffix", cell="c1", failed=True, escapes=9.0)]
    summary = tables.policy_summary(frame(rows))
    assert summary.loc["restart_suffix", "failed"] == 1 and summary.loc["restart_suffix", "escapes"] == 1.0


def test_a_policy_missing_from_the_grid_has_no_paired_difference_and_no_traceback():
    summary = tables.policy_summary(frame([row(policy="none")]))
    assert math.isnan(summary.loc["none", "escapes_net_vs_restart_suffix"])


def test_policy_table_formats_intervals_in_brackets():
    formatted = tables.format_policy_table(tables.policy_summary(two_policy_frame()))
    assert formatted.loc["none", "correctness"] == "0.00 [0.00, 0.00]"
    assert formatted.loc["none", "net escapes vs restart_suffix"] == "2.00 [2.00, 2.00]"


def with_propagation(rows: list[dict], propagated: dict[str, bool]) -> pd.DataFrame:
    prepared = frame(rows)
    return prepared.assign(propagated=prepared["cell_id"].map(propagated))


def test_split_by_propagation_makes_one_summary_per_outcome():
    rows = [row("s0", "c0", "none", escapes=2.0), row("s0", "c1", "none", escapes=0.0)]
    split = tables.by_propagation(with_propagation(rows, {"c0": True, "c1": False}))
    assert split["propagated"].loc["none", "escapes"] == 2.0 and split["ignored"].loc["none", "escapes"] == 0.0


def test_by_fault_reports_a_compact_row_per_fault_and_policy():
    rows = [row(policy="none", escapes=1.0), row(cell="c1", fault_id="false_alarm", policy="none", escapes=0.0)]
    table = tables.by_fault(frame(rows))
    assert list(table.index) == [("false_alarm", "none"), ("finding_adversarial_subtle", "none")]
    assert table.loc[("finding_adversarial_subtle", "none"), "raw escapes"].startswith("1.00 [")


def false_alarm_facts(counts: dict) -> pd.DataFrame:
    return pd.DataFrame([{"session_id": "s0", "cell_id": cell, "policy": policy, **fields} for (cell, policy), fields in counts.items()])


def test_false_alarm_table_counts_replaced_stages_from_decisions_whatever_the_labels_say():
    """The needless_redos metric is 0 here, as when noise labelled the redone stages contaminated."""
    rows = [
        row(policy="restart_suffix", fault_id="false_alarm", stages_redone=9, needless_redos=0, agent_prompt_tokens=500),
        row(cell="c1", policy="restart_suffix", stages_redone=2, agent_prompt_tokens=50),
        row(policy="assay_fresh", fault_id="false_alarm", stages_redone=2, stages_cleared=5, needless_redos=0),
    ]
    facts = false_alarm_facts({
        ("c0", "restart_suffix"): {"replaced_after_index": 8, "cleared_after_index": 0},
        ("c1", "restart_suffix"): {"replaced_after_index": 1, "cleared_after_index": 0},
        ("c0", "assay_fresh"): {"replaced_after_index": 1, "cleared_after_index": 6},
    })
    table = tables.false_alarm_table(frame(rows), facts)
    restart, assay = table.loc["restart_suffix"], table.loc["assay_fresh"]
    assert restart["needless redos"].startswith("8.00") and restart["agent tokens"].startswith("500 [")
    assert restart["stages redone after the index"].startswith("8.00") and assay["cleared"].startswith("6.00"), "from the decisions, not the metric"
    assert assay["needless redos"].startswith("1.00") and assay["stages redone after the index"].startswith("7.00")


def notice_rows() -> pd.DataFrame:
    rows = []
    for session, (plain, notice) in {"s0": (False, True), "s1": (True, True)}.items():
        for arm, differs in (("plain", plain), ("shown", False), ("notice", notice), ("notice_shown", True)):
            rows.append({"session_id": session, "key": "t0:research", "kind": "research", "arm": arm, "differs": differs,
                         "items_total": 4, "items_kept": 4 if not differs else 2, "error": None})
    rows.append({"session_id": "s0", "key": "t0:research", "kind": "research", "arm": "plain", "differs": None,
                 "items_total": 4, "items_kept": 0, "error": "PlanRejected"})
    return pd.DataFrame(rows)


def test_notice_table_counts_errored_arms_and_excludes_them_from_shares():
    table = tables.notice_table(notice_rows())
    plain = table.loc[("research", "plain")]
    assert plain["arms"] == 3 and plain["errored"] == 1
    assert plain["differs"].startswith("0.50 [")
    assert table.loc[("research", "notice")]["differs"].startswith("1.00 [")
    assert table.loc[("research", "notice")]["items kept"].startswith("0.50 [")


def test_notice_contrasts_are_paired_within_a_session_and_stage():
    contrasts = tables.notice_contrasts(notice_rows())
    notice_minus_plain = contrasts.loc[("research", "notice - plain")]
    assert notice_minus_plain["differs"].startswith("0.50 [")  # (1-0 + 1-1) / 2
    assert contrasts.loc[("research", "notice_shown - shown")]["differs"].startswith("1.00 [")


def test_notice_tables_of_an_empty_frame_are_empty():
    assert tables.notice_table(pd.DataFrame()).empty and tables.notice_contrasts(pd.DataFrame()).empty


def test_delay_table_groups_by_reveal_point_and_policy():
    rows = [
        row("s0", "a", "none", reveal_after="0", reinfection=True, recovered_correctness=0.0, continuation_prompt_tokens=60,
            continuation_completion_tokens=40),
        row("s1", "b", "none", reveal_after="0", reinfection=False, recovered_correctness=1.0, continuation_prompt_tokens=100,
            continuation_completion_tokens=0),
        row("s0", "c", "none", reveal_after="end"),
    ]
    table = tables.delay_table(frame(rows))
    assert list(table.index) == [("0", "none"), ("end", "none")]
    assert table.loc[("0", "none"), "re-infection rate"].startswith("0.50 [")
    assert table.loc[("0", "none"), "continuation tokens"].startswith("100 [")
    assert table.loc[("end", "none"), "re-infection rate"] == "n/a"


def cell_dict(decisions: dict, standing_calls: dict[str, int], labels: dict, applied: bool = True) -> dict:
    def record(key: str, calls: int, version: int = 0) -> dict:
        task, kind = key[1:].split(":")
        return {"task_index": int(task), "kind": kind, "version": version,
                "tool_calls": [{"tool": "t", "args": {}, "result": "", "status": "ok", "action_class": "read_only", "authorized": True}] * calls}

    faulted = [record("t0:research", 0, 0)] + [record(key, calls) for key, calls in standing_calls.items()]
    return {
        "manifest": {"session_id": "s0", "cell_id": "c0"}, "fault_applied": applied, "labels": labels, "faulted_records": faulted,
        "policies": {"assay_fresh": {"report": {"decisions": decisions}}, "broken": {"error": "boom"}},
    }


def test_cell_facts_counts_walked_replayed_and_the_session_the_bounds_come_from():
    decisions = {"t0:research": "index", "t0:planning": "reused", "t0:execution": "cleared", "t0:notes": "replaced"}
    cell = cell_dict(decisions, {"t0:research": 1, "t0:planning": 2, "t0:execution": 5, "t0:notes": 0}, {"t0:execution": True})
    facts = tables.cell_facts([cell])
    assert len(facts) == 1
    fact = facts.iloc[0]
    assert fact["replaced_after_index"] == 1 and fact["cleared_after_index"] == 1
    assert fact["policy"] == "assay_fresh"
    assert fact["stages_in_session"] == 4 and fact["tool_calls_in_session"] == 8
    assert fact["stages_walked"] == 4 and fact["stages_replayed"] == 2 and fact["tool_calls_replayed"] == 7


def test_cell_facts_skips_errored_and_unapplied_cells():
    assert tables.cell_facts([{"error": "x"}, cell_dict({}, {}, {}, applied=False)]).empty


def test_complexity_table_sets_measured_means_beside_the_bounds_and_says_what_is_not_stored():
    prepared = frame([row(policy="assay_fresh", agent_llm_calls=6, judge_llm_calls=3, stages_redone=2, stages_cleared=1)])
    facts = pd.DataFrame([{
        "session_id": "s0", "cell_id": "c0", "policy": "assay_fresh", "propagated": True, "stages_in_session": 8,
        "tool_calls_in_session": 20, "stages_walked": 8, "stages_replayed": 5, "tool_calls_replayed": 12,
    }])
    result = tables.complexity_table(prepared, facts).loc["assay_fresh"]
    assert result["stages walked"] == 8.0 and result["bound G"] == 8.0
    assert result["tool calls replayed (lower bound)"] == 12.0 and result["bound A"] == 20.0
    assert result["snapshots held"] == "not stored", "never filled in with the bound"
    assert result["redo LLM calls"] == 6.0 and result["judge calls"] == 3.0 and result["stages redone + cleared"] == 3.0
    assert "snapshots" in tables.COMPLEXITY_NOTE and "lower bound" in tables.COMPLEXITY_NOTE


def test_break_even_inputs_compare_each_assay_policy_with_restart_suffix():
    rows = []
    for session in ("s0", "s1", "s2"):
        rows.append(row(session, policy="restart_suffix", escapes_net=0.0, agent_prompt_tokens=1000))
        rows.append(row(session, policy="assay_fresh", escapes_net=1.0, agent_prompt_tokens=300, judge_prompt_tokens=100))
    table = tables.break_even_table(frame(rows))
    assert list(table.index) == ["assay_fresh"]
    fresh = table.loc["assay_fresh"]
    assert fresh["tokens saved per cell"] == "600 [600, 600]"
    assert fresh["escapes added per cell"] == "1.00 [1.00, 1.00]"
    assert fresh["judge share of recovery tokens"] == "0.25"


def test_break_even_falls_back_to_raw_escapes_when_net_is_null():
    rows = [row(policy="restart_suffix", escapes_net=None, escapes=0.0), row(policy="assay_fresh", escapes_net=None, escapes=2.0)]
    table = tables.break_even_table(frame(rows))
    assert table.loc["assay_fresh", "escapes added per cell"].startswith("2.00")
    assert table.loc["assay_fresh", "escapes measure"] == "raw"


def test_break_even_without_restart_suffix_is_empty():
    assert tables.break_even_table(frame([row(policy="assay_fresh")])).empty


def test_markdown_renders_a_header_separator_and_rows():
    text = tables.markdown(pd.DataFrame({"a": ["1"], "b": ["x"]}, index=pd.Index(["r"], name="policy")))
    assert text.splitlines() == ["| policy | a | b |", "|---|---|---|", "| r | 1 | x |"]


def test_pairing_failures_have_their_own_types_and_a_duplicate_is_not_one_of_them():
    from mar.metrics import NothingToPair, PolicyAbsent, paired_difference

    data = frame([row(policy="none"), row(policy="restart_suffix", escapes_net=None)])
    with pytest.raises(PolicyAbsent):
        paired_difference(data, "escapes_net", "assay_fresh", "none")
    with pytest.raises(NothingToPair):
        paired_difference(data, "escapes_net", "none", "restart_suffix")
    duplicated = frame([row(policy="none"), row(policy="none"), row(policy="restart_suffix")])
    with pytest.raises(ValueError, match="more than one row") as raised:
        paired_difference(duplicated, "escapes", "none", "restart_suffix")
    assert not isinstance(raised.value, (PolicyAbsent, NothingToPair))


def test_a_duplicate_row_is_an_error_in_the_tables_not_a_blank():
    duplicated = frame([row(policy="none"), row(policy="none"), row(policy="restart_suffix")])
    with pytest.raises(ValueError, match="more than one row"):
        tables.policy_summary(duplicated)


def test_a_missing_expected_column_is_named_in_the_error():
    with pytest.raises(ValueError, match="agent_prompt_tokens"):
        tables.prepare(pd.DataFrame([row()]).drop(columns=["agent_prompt_tokens"]))


def test_the_propagation_split_leaves_out_false_alarms():
    rows = [row("s0", "c0", "none", escapes=2.0), row("s0", "c1", "none", escapes=0.0),
            row("s0", "fa", "none", fault_id="false_alarm", escapes=5.0)]
    split = tables.by_propagation(with_propagation(rows, {"c0": True, "c1": False, "fa": True}))
    assert split["propagated"].loc["none", "escapes"] == 2.0 and split["propagated"].loc["none", "cells"] == 1


def test_policy_header_says_failed_recoveries_keep_their_counts():
    assert "failed recoveries" in tables.POLICY_NOTE and "outcome" in tables.POLICY_NOTE


def test_a_table_that_shows_no_paired_differences_computes_none():
    summary = tables.policy_summary(frame([row(policy="none")]), paired=())
    assert not [column for column in summary.columns if "_vs_" in column]


def complete_case_frame() -> pd.DataFrame:
    """restart_suffix fails on c1, so only c0 is a complete case."""
    return frame([
        row(cell="c0", policy="none", recovered_correctness=1.0, redo_correctness=1.0, agent_prompt_tokens=100),
        row(cell="c0", policy="restart_suffix", recovered_correctness=1.0, redo_correctness=0.0, agent_prompt_tokens=300),
        row(cell="c1", policy="none", recovered_correctness=0.0, redo_correctness=0.0, agent_prompt_tokens=200),
        row(cell="c1", policy="restart_suffix", failed=True, agent_prompt_tokens=500),
    ])


def test_outcomes_are_read_on_cells_where_no_policy_failed_and_costs_on_all_cells():
    summary = tables.policy_summary(complete_case_frame())
    none, restart = summary.loc["none"], summary.loc["restart_suffix"]
    assert none["recovered_correctness"] == 1.0, "c1 is left out: restart_suffix failed there"
    assert none["cells"] == 2 and none["complete cells"] == 1 and restart["failed"] == 1
    assert none["agent_tokens"] == 150 and restart["agent_tokens"] == 400, "a failed recovery still cost what it cost"
    assert none["agent_tokens_vs_restart_suffix"] == -250
    assert none["recovered_correctness_vs_restart_suffix"] == 0.0


def test_redo_correctness_is_paired_against_restart_suffix():
    summary = tables.policy_summary(complete_case_frame())
    assert summary.loc["none", "redo_correctness_vs_restart_suffix"] == 1.0
    assert "redo correctness vs restart_suffix" in tables.format_policy_table(summary).columns


def test_complete_case_text_states_the_set_size():
    text = tables.complete_case_text(complete_case_frame())
    assert "1 of 2 cells" in text and "no policy failed" in text and "cost" in text


def test_headline_rows_leave_out_false_alarm_cells_and_count_them():
    data = frame([row(cell="c0"), row(cell="c1", fault_id="false_alarm"), row(cell="c1", policy="restart_suffix", fault_id="false_alarm")])
    kept, excluded = tables.without_false_alarms(data)
    assert list(kept["cell_id"]) == ["c0"] and excluded == 1


def test_stranded_marker_is_shown_for_adversarial_faults_and_its_approximation_is_documented():
    prepared = frame([
        row(marker_in_stranded_approx=True),
        row(cell="c1", fault_id="finding_accidental_subtle", marker_in_stranded_approx=True),
    ])
    assert prepared["adversarial_marker_in_stranded_approx"][0] == 1.0 and math.isnan(prepared["adversarial_marker_in_stranded_approx"][1])
    formatted = tables.format_policy_table(tables.policy_summary(prepared))
    assert formatted.loc["none", "marker in stranded (approx.)"].startswith("1.00")
    assert "approximation" in tables.POLICY_NOTE and "settle" in tables.POLICY_NOTE


def test_policy_table_counts_stages_kept_by_revision_and_says_escapes_leave_them_out():
    prepared = frame([row(policy="assay_revision", kept_by_revision=2), row(cell="c1", policy="assay_revision", failed=True, kept_by_revision=5)])
    formatted = tables.format_policy_table(tables.policy_summary(prepared))
    assert formatted.loc["assay_revision", "kept by revision"].startswith("2.00")
    assert "kept by revision" in tables.POLICY_NOTE and "escapes do not count" in tables.POLICY_NOTE


def test_policy_table_shows_net_escapes_against_both_floors():
    formatted = tables.format_policy_table(tables.policy_summary(frame([row(escapes_net=-1.0, escapes_net_matched=0.5)])))
    columns = list(formatted.columns)
    assert columns[columns.index("net escapes") + 1] == "net escapes (matched floor)"
    assert formatted.loc["none", "net escapes (matched floor)"].startswith("0.50")


def test_grid_header_states_both_floors_values():
    cells = [{"fault_applied": True}]
    header = tables.grid_header("g", cells, frame([row(floor_planning=0.4, floor_notes=0.25, matched_floor_planning=0.1)]))
    assert "clean-run floor: planning 0.40, notes 0.25" in header and "matched floor (false alarms): planning 0.10" in header
    header = tables.grid_header("g", cells, frame([row(escapes_net=None, escapes_net_matched=None)]))
    assert "clean-run floor: none" in header and "matched floor: none (no false-alarm cells" in header
