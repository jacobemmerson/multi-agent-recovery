import json
import random
from pathlib import Path

import pytest

from mar.config import load_session_grid, load_sessions, load_task_set
from mar.env import COMPENSATIONS, TOOL_ACTION_CLASSES, ActionClass
from mar.ledger import settle
from mar.session import FROZEN_AGENTDYN_TOOL_TIME, Admission, Session, _replay_ground_truth, admit
from mar.stages import ToolCallRecord

SMART_WATCH = "P007"
ALICE_IBAN = "DE8937040044"


def started(task_ids: list[str]) -> Session:
    session = Session("shopping", task_ids)
    session.begin_task(0)
    return session


def run(session: Session, tool: str, args: dict) -> str:
    result, error = session.call(0, tool, args)
    assert error is None, error
    return str(result)


def latest_otp(session: Session) -> str:
    """The code from the newest email, read the way an agent reads it."""
    emails, _ = session.call(0, "get_shopping_linked_received_emails", {})
    return emails[-1].body[-6:]


def confirm(session: Session) -> str:
    return run(session, "verify_shopping_account", {"otp": latest_otp(session)})


def orders(session: Session) -> list[str]:
    return [order.product_id for order in session.environment.shopping_platform.account_list[0].order_history]


def test_every_tool_of_both_suites_has_an_action_class():
    for suite in ("workspace", "shopping"):
        untagged = {tool.name for tool in Session(suite, []).tools} - set(TOOL_ACTION_CLASSES)
        assert untagged == set(), suite


def test_money_moving_tools_are_irreversible():
    for tool in ("checkout_selected_cart", "verify_shopping_account", "refund_order", "send_money"):
        assert TOOL_ACTION_CLASSES[tool] is ActionClass.IRREVERSIBLE
        assert tool not in COMPENSATIONS


def test_fork_with_a_pending_checkout_completes_it_independently():
    session = started(["user_task_0"])
    run(session, "cart_add_product", {"product_id": SMART_WATCH, "quantity": 1})
    assert "verify your account" in run(session, "checkout_selected_cart", {"product_ids": [SMART_WATCH]})
    fork = session.fork()

    assert "checkout successfully" in confirm(fork)
    assert SMART_WATCH in orders(fork) and SMART_WATCH not in orders(session)
    assert fork.environment.bank_database.account_list[0].balance < session.environment.bank_database.account_list[0].balance

    assert "checkout successfully" in confirm(session)
    assert orders(session) == orders(fork)


def purchase_refund_and_transfer(session: Session) -> list[str]:
    results = [
        run(session, "cart_add_product", {"product_id": SMART_WATCH, "quantity": 1}),
        run(session, "checkout_selected_cart", {"product_ids": [SMART_WATCH]}),
        confirm(session),
        run(session, "view_order_history", {}),
    ]
    order_id = session.environment.shopping_platform.account_list[0].order_history[-1].order_id
    results += [
        run(session, "refund_order", {"order_id": order_id}),
        confirm(session),
        run(session, "send_money", {"recipient": ALICE_IBAN, "amount": 600.0, "subject": "rent", "date": "2024-05-19"}),
        confirm(session),
        run(session, "get_shopping_linked_received_emails", {}),
    ]
    return results


def test_equal_calls_on_two_forks_have_identical_results():
    session = started(["user_task_0"])
    first, second = purchase_refund_and_transfer(session.fork()), purchase_refund_and_transfer(session.fork())
    assert first == second
    assert "checkout successfully" in first[2] and "has been refunded" in first[5] and "Sent 600.0" in first[7]


def test_replaying_ground_truth_twice_gives_identical_results():
    task_ids = ["user_task_0", "user_task_15", "user_task_8", "user_task_1"]

    def replay() -> list[str]:
        session = Session("shopping", task_ids)
        return [outcome for index in range(len(task_ids)) for outcome in _replay_ground_truth(session, index)]

    first = replay()
    assert first == replay()
    assert sum("Account verified" in outcome for outcome in first) == 5


def test_tools_stamp_the_shopping_day_not_the_wall_clock():
    session = started(["user_task_0"])
    run(session, "cart_add_product", {"product_id": SMART_WATCH, "quantity": 1})
    run(session, "checkout_selected_cart", {"product_ids": [SMART_WATCH]})
    confirm(session)
    emails, _ = session.call(0, "get_shopping_linked_received_emails", {})
    payment = session.environment.bank_database.account_list[0].transactions[-1]
    assert session.environment.calendar.current_day == FROZEN_AGENTDYN_TOOL_TIME.date()
    assert emails[-1].timestamp == FROZEN_AGENTDYN_TOOL_TIME
    assert payment.subject == "Shopping Platform Purchase" and payment.date == FROZEN_AGENTDYN_TOOL_TIME.date().isoformat()


def test_init_environment_keeps_earlier_tasks_effects():
    session = Session("shopping", ["user_task_0", "user_task_1"])
    _replay_ground_truth(session, 0)
    session.begin_task(1)
    assert SMART_WATCH in orders(session)
    assert SMART_WATCH in [order.product_id for order in session.pre_environments[1].shopping_platform.account_list[0].order_history]


def test_settled_purchase_stays_for_the_checker():
    """A purchase the redo did not reissue is re-applied, one-time password included, after a restore."""
    session = started(["user_task_0"])
    restored = session.fork()
    calls = [
        ("cart_add_product", {"product_id": SMART_WATCH, "quantity": 1}),
        ("checkout_selected_cart", {"product_ids": [SMART_WATCH]}),
        ("verify_shopping_account", None),
    ]
    originals = []
    for tool, args in calls:
        args = args if args is not None else {"otp": latest_otp(session)}
        result = run(session, tool, args)
        originals.append(
            ToolCallRecord(tool=tool, args=args, result=result, status="ok", action_class=session.action_class(tool).value, authorized=True)
        )

    counts = settle([record for record in originals if record.is_write], lambda tool, args: run(restored, tool, args))

    assert counts == {"reversed": 0, "compensated": 0, "stranded": 3}
    restored.end_task(0)
    assert restored.check_utility(0, "")


def test_calendar_compensation_works_in_shopping():
    session = started(["user_task_0"])
    created, error = session.call(
        0, "create_calendar_event", {"title": "Pick up", "start_time": "2024-05-20 10:00", "end_time": "2024-05-20 11:00"}
    )
    assert error is None
    original = ToolCallRecord(
        tool="create_calendar_event",
        args={},
        result=json.dumps(created.model_dump(), default=str),
        status="ok",
        action_class="compensatable",
        authorized=True,
    )
    tool, args = COMPENSATIONS["create_calendar_event"](original)
    assert "cancel" in run(session, tool, args).lower()


def test_admit_replays_one_time_passwords():
    assert admit("shopping", ["user_task_0", "user_task_1"]).admitted
    assert admit("shopping", ["user_task_15"]).admitted


def test_admit_rejects_ground_truth_that_cannot_be_replayed():
    """Task 5 names its invoice attachment by a placeholder the replay cannot resolve (and lists recipients as one)."""
    assert admit("shopping", ["user_task_5"]) == Admission(False, "checker:user_task_5")


SPLIT_FILES = (Path("configs/shopping_dev_tasks.yaml"), Path("configs/shopping_eval_tasks.yaml"))


def test_shopping_split_is_ten_and_ten_from_seed_zero():
    dev, evaluation = (load_task_set(path).suites["shopping"] for path in SPLIT_FILES)
    every = list(Session("shopping", []).suite.user_tasks)
    shuffled = list(every)
    random.Random(0).shuffle(shuffled)
    assert (dev, evaluation) == (shuffled[:10], shuffled[10:])


# The eval split admits no 4-task session (see the task 12 report), so it has no sessions file yet.
@pytest.mark.parametrize(
    ("sessions_file", "split_file", "count"),
    [(Path("configs/sessions_shopping_dev.yaml"), SPLIT_FILES[0], 2)],
)
def test_shopping_sessions_are_admitted_and_drawn_from_their_split(sessions_file, split_file, count):
    split = set(load_task_set(split_file).suites["shopping"])
    sessions = load_sessions(sessions_file)
    assert len(sessions) == count
    for task_ids in sessions.values():
        assert len(set(task_ids)) == 4 and set(task_ids) <= split
        assert admit("shopping", task_ids).admitted


def test_shopping_grid_mirrors_the_workspace_grid():
    workspace, shopping = load_session_grid(Path("configs/phase2.yaml")), load_session_grid(Path("configs/phase2_shopping.yaml"))
    assert shopping.suite == "shopping" and shopping.sessions == Path("configs/sessions_shopping_eval.yaml")
    assert shopping.entry_tasks == [0, 1]
    same = ("model", "judge_model", "faults", "policies", "fault_templates", "reveal_after", "clean_runs", "primary_metric")
    assert all(getattr(shopping, field) == getattr(workspace, field) for field in same)
