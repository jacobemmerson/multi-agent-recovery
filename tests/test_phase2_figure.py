import pandas as pd

from scripts import phase2_figure as figure
from tests.test_phase2_tables import frame, row, with_propagation


def propagated_frame() -> pd.DataFrame:
    rows = []
    for session in ("s0", "s1"):
        rows += [
            row(session, "p", "none", escapes=2.0, escapes_net=1.5),
            row(session, "p", "restart_suffix", escapes=0.0, escapes_net=-0.5, agent_prompt_tokens=900, judge_prompt_tokens=100),
            row(session, "i", "none", escapes=0.0, escapes_net=0.0),
            row(session, "i", "restart_suffix", escapes=0.0, escapes_net=-0.25, agent_prompt_tokens=800),
        ]
    return with_propagation(rows, {"p": True, "i": False})


def correctness_frame() -> pd.DataFrame:
    """In cell c both policies finish; in f restart_suffix fails and fa is a false alarm, so only c is plotted."""
    rows = []
    for session in ("s0", "s1"):
        rows += [
            row(session, "c", "none", recovered_correctness=0.0, redo_correctness=0.5),
            row(session, "c", "restart_suffix", recovered_correctness=1.0, redo_correctness=1.0, agent_prompt_tokens=1000),
            row(session, "f", "none", recovered_correctness=1.0, redo_correctness=1.0),
            row(session, "f", "restart_suffix", failed=True, agent_prompt_tokens=5000),
            row(session, "fa", "none", fault_id="false_alarm", recovered_correctness=1.0, redo_correctness=1.0),
            row(session, "fa", "restart_suffix", fault_id="false_alarm", agent_prompt_tokens=9000),
        ]
    return frame(rows)


def point(points: pd.DataFrame, panel: str, policy: str) -> pd.Series:
    return points[(points["panel"] == panel) & (points["policy"] == policy)].iloc[0]


def test_points_hold_agent_tokens_and_both_correctness_readings_on_complete_fault_cells():
    points = figure.points(correctness_frame())
    assert set(points["panel"]) == {"recovered_correctness", "redo_correctness"}
    none, restart = point(points, "recovered_correctness", "none"), point(points, "recovered_correctness", "restart_suffix")
    assert none["x"] == 0 and none["y"] == 0.0, "the failed cell and the false alarm are left out"
    assert restart["x"] == 1000 and restart["y"] == 1.0
    assert restart["x_lo"] <= restart["x"] <= restart["x_hi"] and restart["y_lo"] <= restart["y"] <= restart["y_hi"]
    assert point(points, "redo_correctness", "none")["y"] == 0.5


def test_correctness_figure_is_written_as_pdf_and_png(tmp_path):
    figure.draw(correctness_frame(), "grid", tmp_path)
    for suffix in ("png", "pdf"):
        assert (tmp_path / f"cost_vs_correctness_grid.{suffix}").stat().st_size > 0


def test_escape_points_hold_each_policys_cost_and_net_escapes_per_panel():
    points, measure = figure.escape_points(propagated_frame())
    assert measure == "net"
    restart = point(points, "propagated", "restart_suffix")
    assert restart["x"] == 1000 and restart["y"] == -0.5
    assert restart["x_lo"] <= restart["x"] <= restart["x_hi"] and restart["y_lo"] <= restart["y"] <= restart["y_hi"]
    assert set(points["panel"]) == {"propagated", "ignored"}


def test_escape_points_fall_back_to_raw_escapes_without_a_floor():
    unnetted = propagated_frame().assign(escapes_net=float("nan"))
    points, measure = figure.escape_points(unnetted)
    assert measure == "raw"
    assert point(points, "propagated", "none")["y"] == 2.0


def test_x_scale_is_symlog_only_when_positive_costs_spread_by_a_factor_of_twenty():
    assert figure.x_scale(pd.Series([0.0, 100.0, 150.0])) == ("linear", None)
    assert figure.x_scale(pd.Series([0.0, 100.0, 5000.0])) == ("symlog", 100.0)
    assert figure.x_scale(pd.Series([0.0, 0.0])) == ("linear", None)


def test_escapes_figure_is_written_as_pdf_and_png(tmp_path):
    figure.draw_escapes(propagated_frame(), "grid", tmp_path)
    for suffix in ("png", "pdf"):
        assert (tmp_path / f"cost_vs_escapes_grid.{suffix}").stat().st_size > 0


def test_error_bars_never_have_a_negative_length():
    assert figure.error_bar(1.0, 1.0000001, 0.9) == [[0.0], [0.0]]
    assert figure.error_bar(2.0, 1.0, 4.0) == [[1.0], [2.0]]


def test_a_policy_with_no_value_is_left_out_of_the_drawing_without_failing(tmp_path):
    data = propagated_frame()
    data.loc[data["policy"] == "restart_suffix", ["escapes", "escapes_net", "recovered_correctness"]] = float("nan")
    figure.draw_escapes(data, "gap", tmp_path)
    figure.draw(data, "gap", tmp_path)
    assert (tmp_path / "cost_vs_escapes_gap.png").stat().st_size > 0
    assert (tmp_path / "cost_vs_correctness_gap.png").stat().st_size > 0
