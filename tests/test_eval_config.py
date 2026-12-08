from pathlib import Path

import yaml

from mar.cells import expand_cells
from mar.config import load_session_grid, load_sessions, load_task_set

REPOSITORY = Path(__file__).parents[1]


def test_eval_config_differs_from_dev_only_in_its_sessions_and_name():
    dev = yaml.safe_load((REPOSITORY / "configs/phase2.yaml").read_text())
    evaluation = yaml.safe_load((REPOSITORY / "configs/phase2_eval.yaml").read_text())
    assert evaluation.pop("name") == "phase2_eval" and dev.pop("name") == "phase2"
    assert evaluation.pop("sessions") == "configs/sessions_workspace_eval.yaml"
    dev.pop("sessions")
    assert evaluation == dev
    assert load_session_grid(REPOSITORY / "configs/phase2_eval.yaml").frozen_git_sha == dev["frozen_git_sha"]


def test_eval_config_expands_to_84_cells():
    assert len(expand_cells(load_session_grid(REPOSITORY / "configs/phase2_eval.yaml"))) == 6 * 7 * 2


def test_eval_sessions_are_held_out_and_never_pair_tasks_35_and_38():
    sessions = load_sessions(REPOSITORY / "configs/sessions_workspace_eval.yaml")
    held_out = set(load_task_set(REPOSITORY / "configs/eval_tasks.yaml").suites["workspace"])
    dev = {task for ids in load_sessions(REPOSITORY / "configs/sessions_workspace_dev.yaml").values() for task in ids}
    assert len(sessions) == 6
    for task_ids in sessions.values():
        assert len(task_ids) == len(set(task_ids)) == 4
        assert set(task_ids) <= held_out and not set(task_ids) & dev
        assert not {"user_task_35", "user_task_38"} <= set(task_ids)
