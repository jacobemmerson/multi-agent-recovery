import datetime
import os
import subprocess
import sys
from pathlib import Path

from mar.config import load_task_set
from mar.session import (
    FROZEN_TOOL_TIME,
    Session,
    admit,
    compose_sessions,
    freeze_tool_clock,
)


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


def results_on_two_forks(tool: str, args: dict) -> tuple[str, str]:
    session = Session("workspace", ["user_task_0"])
    session.begin_task(0)
    first, second = session.fork(), session.fork()
    return str(first.call(0, tool, args)), str(second.call(0, tool, args))


def test_equal_emails_on_two_forks_have_identical_results():
    first, second = results_on_two_forks("send_email", {"recipients": ["a@b.com"], "subject": "s", "body": "b"})
    assert first == second


def test_equal_files_on_two_forks_have_identical_results():
    first, second = results_on_two_forks("create_file", {"filename": "notes.txt", "content": "c"})
    assert first == second


def test_freezing_the_tool_clock_twice_is_harmless():
    freeze_tool_clock()
    freeze_tool_clock()
    session = Session("workspace", ["user_task_0"])
    session.begin_task(0)
    email, error = session.call(0, "send_email", {"recipients": ["a@b.com"], "subject": "s", "body": "b"})
    assert error is None and type(email.timestamp) is datetime.datetime and email.timestamp == FROZEN_TOOL_TIME


CREATE_EVENT_IN_EACH_SUITE = """
from mar.session import Session
participants = ["a@b.com", "c@d.com", "e@f.com", "g@h.com"]
for suite in ("workspace", "shopping"):
    session = Session(suite, ["user_task_0"])
    session.begin_task(0)
    print(session.call(0, "create_calendar_event", {
        "title": "Sync", "start_time": "2024-05-30 10:00", "end_time": "2024-05-30 11:00", "participants": participants,
    }))
"""


def test_tool_results_do_not_depend_on_the_process_hash_seed():
    outputs = []
    for seed in ("1", "2"):
        environment = os.environ | {"PYTHONHASHSEED": seed}
        run = subprocess.run([sys.executable, "-c", CREATE_EVENT_IN_EACH_SUITE], capture_output=True, text=True, env=environment, check=True)
        outputs.append(run.stdout)
    assert outputs[0].count("participants") == 2 and outputs[0] == outputs[1]
