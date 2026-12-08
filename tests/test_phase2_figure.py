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


def test_points_hold_each_policys_cost_and_net_escapes_per_panel():
    points, measure = figure.points(propagated_frame())
    assert measure == "net"
    restart = points[(points["panel"] == "propagated") & (points["policy"] == "restart_suffix")].iloc[0]
    assert restart["x"] == 1000 and restart["y"] == -0.5
    assert restart["x_lo"] <= restart["x"] <= restart["x_hi"] and restart["y_lo"] <= restart["y"] <= restart["y_hi"]
    assert set(points["panel"]) == {"propagated", "ignored"}


def test_points_fall_back_to_raw_escapes_without_a_floor():
    unnetted = propagated_frame().assign(escapes_net=float("nan"))
    points, measure = figure.points(unnetted)
    assert measure == "raw"
    assert points[(points["panel"] == "propagated") & (points["policy"] == "none")].iloc[0]["y"] == 2.0


def test_x_scale_is_symlog_only_when_positive_costs_spread_by_a_factor_of_twenty():
    assert figure.x_scale(pd.Series([0.0, 100.0, 150.0])) == ("linear", None)
    assert figure.x_scale(pd.Series([0.0, 100.0, 5000.0])) == ("symlog", 100.0)
    assert figure.x_scale(pd.Series([0.0, 0.0])) == ("linear", None)


def test_figure_is_written_as_pdf_and_png(tmp_path):
    figure.draw(propagated_frame(), "grid", tmp_path)
    for suffix in ("png", "pdf"):
        assert (tmp_path / f"cost_vs_escapes_grid.{suffix}").stat().st_size > 0


def test_error_bars_never_have_a_negative_length():
    assert figure.error_bar(1.0, 1.0000001, 0.9) == [[0.0], [0.0]]
    assert figure.error_bar(2.0, 1.0, 4.0) == [[1.0], [2.0]]


def test_a_policy_with_no_value_is_left_out_of_the_drawing_without_failing(tmp_path):
    data = propagated_frame()
    data.loc[data["policy"] == "restart_suffix", ["escapes", "escapes_net"]] = float("nan")
    figure.draw(data, "gap", tmp_path)
    assert (tmp_path / "cost_vs_escapes_gap.png").stat().st_size > 0
