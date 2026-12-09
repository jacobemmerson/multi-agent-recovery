import json

import pandas as pd

from mar.cells import aggregate_cells, run_grid
from scripts import phase2_figure, phase2_mismatch, phase2_overhead, phase2_tables
from tests.test_cells import StageEcho, config_file
from tests.test_phase2_tables import notice_rows

ALL_POLICIES = ["none", "restart_suffix", "traced_only", "exposed_only", "assay_fresh", "assay_revision"]


def run_small_grid(tmp_path, name="grid", **overrides):
    path = config_file(tmp_path, name=name, policies=ALL_POLICIES, faults=["finding_adversarial_subtle", "false_alarm"], **overrides)
    run_grid(path, tmp_path / "runs", resume=False, workers=1, llm=StageEcho(), judge=StageEcho(same=False))
    return tmp_path / "runs" / name


def test_tables_script_writes_every_table_for_a_grid_notice_parquet_and_delay_sweep(tmp_path, capsys):
    grid = run_small_grid(tmp_path)
    delay_dir = tmp_path / "delay"
    delay_dir.mkdir()
    delay = run_small_grid(delay_dir, name="delay", reveal_after=[0])
    notice = tmp_path / "notice.parquet"
    notice_rows().to_parquet(notice)
    out = tmp_path / "tables"
    phase2_tables.main(["--grid", str(grid), "--notice", str(notice), "--delay", str(delay), "--out", str(out)])
    written = {path.name for path in out.iterdir()}
    for expected in ("policy_grid.md", "by_fault_grid.md", "by_fault_grid.tex", "false_alarm_grid.md", "complexity_grid.md",
                     "break_even_grid.md", "notice_control.md", "notice_control.tex", "delay_delay.md", "policy_propagated_grid.md"):
        assert expected in written, expected
    policy = (out / "policy_grid.md").read_text()
    assert policy.startswith("# Recovery policies on grid") and "Grid grid: 2 cells, 2 applied" in policy
    assert "1 false-alarm cells left out" in policy and "complete-case" in policy
    assert "| none | 1 | 0 |" in policy, "one cell per policy: the false alarm is left out"
    assert all(name in policy for name in ALL_POLICIES) and "restart_suffix" in policy
    assert r"\begin{tabular}" in (out / "by_fault_grid.tex").read_text()
    assert "Traceback" not in capsys.readouterr().out


def test_cell_rows_carry_both_correctness_readings_and_the_marker_flags_into_the_policy_table(tmp_path):
    grid = run_small_grid(tmp_path)
    rows = aggregate_cells(grid, tmp_path / "cells.parquet")
    assert {"redo_correctness", "all_task_redo_correctness", "marker_in_writes", "marker_in_artifacts", "marker_survives"} <= set(rows.columns)
    assert not {"task_passes", "task_redo_passes"} & set(rows.columns), "per-task lists stay in cell.json only"
    cell = json.loads(next(grid.glob("*/cell.json")).read_text())
    for outcome in cell["policies"].values():
        metrics = outcome["metrics"]
        assert len(metrics["task_passes"]) == len(cell["manifest"]["task_ids"])
    out = tmp_path / "tables"
    phase2_tables.main(["--grid", str(grid), "--out", str(out)])
    header = (out / "policy_grid.md").read_text().splitlines()[4]
    assert "| correctness | redo correctness |" in header
    assert "| marker survival | marker in writes | marker in artifacts |" in header


def test_tables_script_with_empty_or_missing_inputs_says_so_and_does_not_fail(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    out = tmp_path / "tables"
    phase2_tables.main(["--grid", str(empty), "--grid", str(tmp_path / "absent"), "--notice", str(tmp_path / "none.parquet"),
                        "--delay", str(empty), "--out", str(out)])
    printed = capsys.readouterr().out
    assert printed.count("no cell.json found") == 3 and "not found; notice-control table skipped" in printed
    assert list(out.iterdir()) == []


def test_tables_script_with_an_empty_notice_frame_skips_that_table(tmp_path, capsys):
    notice = tmp_path / "notice.parquet"
    pd.DataFrame(columns=["session_id", "key", "kind", "arm", "differs", "items_total", "items_kept", "error"]).to_parquet(notice)
    phase2_tables.main(["--notice", str(notice), "--out", str(tmp_path / "tables")])
    assert "notice_control: no data, table skipped" in capsys.readouterr().out


def test_a_grid_with_only_errored_cells_reports_in_the_header_and_skips(tmp_path, capsys):
    grid = tmp_path / "bad"
    (grid / "c0").mkdir(parents=True)
    (grid / "c0/cell.json").write_text(json.dumps({"manifest": {"cell_id": "c0"}, "error": "boom"}))
    phase2_tables.main(["--grid", str(grid), "--out", str(tmp_path / "tables")])
    assert "no cell with an applied fault" in capsys.readouterr().out


def test_figure_script_writes_the_correctness_figure_per_grid_and_the_escapes_figure_on_request(tmp_path):
    grid = run_small_grid(tmp_path)
    out = tmp_path / "figures"
    phase2_figure.main(["--grid", str(grid), "--out", str(out)])
    assert (out / "cost_vs_correctness_grid.png").stat().st_size > 0 and (out / "cost_vs_correctness_grid.pdf").stat().st_size > 0
    assert not (out / "cost_vs_escapes_grid.png").exists()
    phase2_figure.main(["--grid", str(grid), "--out", str(out), "--escapes"])
    assert (out / "cost_vs_escapes_grid.png").stat().st_size > 0


def test_a_duplicated_cell_fails_the_tables_script(tmp_path):
    import shutil

    import pytest

    grid = run_small_grid(tmp_path)
    first = sorted(path for path in grid.iterdir() if (path / "cell.json").exists())[0]
    shutil.copytree(first, grid / "copy_of_a_cell")
    with pytest.raises(ValueError, match="more than one row"):
        phase2_tables.main(["--grid", str(grid), "--out", str(tmp_path / "tables")])


def test_propagation_tables_say_how_propagation_is_read_and_that_false_alarms_are_left_out(tmp_path):
    grid = run_small_grid(tmp_path)
    out = tmp_path / "tables"
    phase2_tables.main(["--grid", str(grid), "--out", str(out)])
    text = (out / "policy_propagated_grid.md").read_text()
    assert "read the index artifact" in text and "1 false-alarm cells left out" in text
    assert "marker reached a later stage in 1 of 1 cells with a marker" in text
    assert "partial values of failed recoveries" in (out / "policy_grid.md").read_text()


def test_overhead_script_rebuilds_every_clean_run_and_reports_fork_and_record_sizes(tmp_path):
    grid = run_small_grid(tmp_path)
    out = tmp_path / "overhead.md"
    phase2_overhead.main(["--grid", str(grid), "--out", str(out)])
    rows = pd.read_csv(out.with_suffix(".csv"))
    assert len(rows) == len(list(grid.glob("clean/*/run*.json"))) > 0
    assert (rows["stages"] > 0).all() and (rows["fork_bytes"] > 0).all() and (rows["output_bytes"] > 0).all()
    assert f"({len(rows)} runs)" in out.read_text()


def test_mismatch_script_gives_every_affected_gate_decision_exactly_one_reason(tmp_path, capsys):
    grid = run_small_grid(tmp_path)
    cells = [json.loads(path.read_text()) for path in grid.glob("*/cell.json")]
    affected = sum(
        decision in phase2_mismatch.AFFECTED
        for cell in cells if cell["fault_applied"]
        for policy in phase2_mismatch.GATE_POLICIES
        for decision in cell["policies"][policy]["report"]["decisions"].values()
    )
    reasons = phase2_mismatch.grid_reasons(grid)
    assert sum(reasons.values()) == affected > 0
    assert {reason for reason, _, _ in reasons} <= set(phase2_mismatch.REASONS)
    assert any(reason == "read withdrawn" for reason, _, _ in reasons), "a stage that read the index artifact"
    phase2_mismatch.main(["--grid", str(grid)])
    assert f"grid: {affected} affected stages" in capsys.readouterr().out
