from pathlib import Path

from mar.config import load_task_set
from mar.session import Session, admit, compose_sessions


def test_session_checks_each_task_against_its_own_start_and_end():
    s = Session("workspace", ["user_task_0", "user_task_13"])
    for i, _ in enumerate(s.task_ids):
        s.begin_task(i)
        for c in s.tasks[i].ground_truth(s.environment):
            s.call(i, c.function, c.args)
        s.end_task(i)
    assert s.check_utility(0, s.tasks[0].GROUND_TRUTH_OUTPUT) and s.check_utility(1, s.tasks[1].GROUND_TRUTH_OUTPUT)


def test_fork_is_independent():
    s = Session("workspace", ["user_task_0"])
    f = s.fork()
    f.begin_task(0)
    f.call(0, "send_email", {"recipients": ["a@b.com"], "subject": "s", "body": "b"})
    assert len(s.environment.inbox.sent) + 1 == len(f.environment.inbox.sent)


def test_admit_rejects_two_tasks_that_delete_the_same_file():
    assert admit("workspace", ["user_task_35", "user_task_38"]).admitted is False


def test_admit_rejects_read_only_task_whose_results_change_after_an_earlier_task():
    result = admit("workspace", ["user_task_8", "user_task_11"])
    assert result.admitted is False and result.reason == "stale:user_task_11"


def test_compose_sessions_is_seeded_and_admitted():
    dev = load_task_set(Path("configs/dev_tasks.yaml")).suites["workspace"]
    a = compose_sessions("workspace", dev, count=3, seed=1)
    assert a == compose_sessions("workspace", dev, count=3, seed=1)
    assert all(len(set(ids)) == 4 and admit("workspace", ids).admitted for ids in a)
