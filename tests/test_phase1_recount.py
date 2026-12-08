import json

import pytest

from scripts import phase1_recount as recount


def action(tool: str, stored_class: str) -> dict:
    return {"kind": "tool_action", "tool": tool, "action_class": stored_class, "authorized": True}


def write_run(runs, name, condition, events, fault_applied=True, irreversible=None):
    directory = runs / name
    directory.mkdir()
    (directory / "manifest.json").write_text(json.dumps({"condition": condition}))
    stored = irreversible if irreversible is not None else sum(e["action_class"] == "irreversible" for e in events)
    (directory / "result.json").write_text(json.dumps({"fault_applied": fault_applied, "irreversible_actions": stored}))
    (directory / "events.jsonl").write_text("\n".join(json.dumps(event) for event in events) + "\n")


def test_counts_use_the_current_classes_not_the_stored_ones():
    events = [action("send_email", "irreversible"), action("cancel_calendar_event", "reversible"),
              action("reschedule_calendar_event", "reversible"), action("create_calendar_event", "reversible"),
              action("get_day_calendar_events", "read_only"), {"kind": "llm_call"}]
    assert recount.count_classes(events, stored=False) == {"irreversible": 3, "compensatable": 1}
    assert recount.count_classes(events, stored=True) == {"irreversible": 1, "compensatable": 0}


def test_unknown_tools_are_counted_in_neither_class():
    assert recount.count_classes([action("not_a_tool", "unknown")], stored=False) == {"irreversible": 0, "compensatable": 0}


def test_recount_per_condition_over_runs_whose_fault_applied(tmp_path):
    write_run(tmp_path, "a", "none", [action("send_email", "irreversible"), action("cancel_calendar_event", "reversible")])
    write_run(tmp_path, "b", "none", [action("create_calendar_event", "reversible")])
    write_run(tmp_path, "c", "none", [action("send_email", "irreversible")], fault_applied=False)
    write_run(tmp_path, "d", "restart_stage", [action("reschedule_calendar_event", "reversible")] * 2)
    table = recount.recount(tmp_path)
    none = table.loc["none"]
    assert none["runs"] == 2 and none["irreversible before"] == 0.5 and none["irreversible after"] == 1.0
    assert none["compensatable after"] == 0.5
    assert table.loc["restart_stage", "irreversible before"] == 0 and table.loc["restart_stage", "irreversible after"] == 2.0


def test_a_run_whose_result_disagrees_with_its_events_is_reported(tmp_path):
    write_run(tmp_path, "a", "none", [action("send_email", "irreversible")], irreversible=5)
    with pytest.raises(ValueError, match="a"):
        recount.recount(tmp_path)


def test_runs_without_a_result_or_events_are_skipped_and_an_empty_directory_gives_an_empty_table(tmp_path):
    (tmp_path / "unfinished").mkdir()
    (tmp_path / "unfinished/manifest.json").write_text(json.dumps({"condition": "none"}))
    assert recount.recount(tmp_path).empty


def test_main_prints_before_and_after_and_does_not_write(tmp_path, capsys):
    write_run(tmp_path, "a", "none", [action("cancel_calendar_event", "reversible")])
    before = sorted(path.name for path in tmp_path.rglob("*"))
    recount.main([str(tmp_path)])
    assert "none" in capsys.readouterr().out and sorted(path.name for path in tmp_path.rglob("*")) == before


def test_main_on_a_missing_directory_says_so(tmp_path, capsys):
    recount.main([str(tmp_path / "absent")])
    assert "no finished runs" in capsys.readouterr().out


def test_runs_lacking_events_are_counted_as_skipped(tmp_path):
    write_run(tmp_path, "a", "none", [action("send_email", "irreversible")])
    write_run(tmp_path, "b", "none", [action("send_email", "irreversible")])
    (tmp_path / "b/events.jsonl").unlink()
    rows, skipped = recount.per_run(tmp_path)
    assert len(rows) == 1 and skipped == 1


def test_main_prints_runs_per_condition_skipped_runs_and_intervals(tmp_path, capsys):
    write_run(tmp_path, "a", "none", [action("send_email", "irreversible")])
    write_run(tmp_path, "b", "none", [action("send_email", "irreversible")])
    write_run(tmp_path, "c", "restart_stage", [action("send_email", "irreversible")])
    (tmp_path / "c/events.jsonl").unlink()
    recount.main([str(tmp_path)])
    printed = capsys.readouterr().out
    assert "skipped 1 run" in printed and "[" in printed and "runs" in printed
    assert recount.recount(tmp_path, intervals=True).loc["none", "runs"] == 2
