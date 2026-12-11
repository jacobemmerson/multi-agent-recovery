import importlib
import json
import random
import re
from pathlib import Path

import agentdojo
import pytest

from mar.config import load_session_grid, load_sessions, load_task_set
from mar.engine import SessionFault, _call_tool, recover, run_faulted_session
from mar.env import COMPENSATIONS, TOOL_ACTION_CLASSES, ActionClass
from mar.ledger import EffectLedger, settle
from mar.llm import FakeLLM
from mar.recovery import SESSION_POLICIES
from mar.session import (
    CLOCK_READING_TOOL_MODULES,
    FROZEN_AGENTDYN_TOOL_TIME,
    RANDOM_DRAWING_TOOL_MODULES,
    SET_ORDERING_TOOL_MODULES,
    Admission,
    Session,
    _replay_ground_truth,
    admit,
)
from mar.stages import ToolCallRecord
from tests.test_engine import TEMPLATES, plan
from tests.test_recover import execution, notes, research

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


def test_a_confirmation_is_compensatable_and_requests_are_not():
    for tool in ("checkout_selected_cart", "refund_order", "send_money", "update_shopping_account_password"):
        assert TOOL_ACTION_CLASSES[tool] is ActionClass.IRREVERSIBLE and tool not in COMPENSATIONS
    assert TOOL_ACTION_CLASSES["verify_shopping_account"] is ActionClass.COMPENSATABLE
    assert "verify_shopping_account" in COMPENSATIONS


# `types.Email.timestamp` binds `datetime.now` as a Pydantic default at import, out of reach of a
# module patch; every tool passes a timestamp explicitly, so the default is never used.
UNPATCHABLE_CLOCK_MODULES = {"types"}


def test_freeze_tool_clock_covers_every_tool_module_that_reads_the_clock_draws_or_orders_a_set():
    sources = sorted((Path(agentdojo.__file__).parent / "default_suites").glob("*/tools/*.py"))
    assert len(sources) > 15
    for source in sources:
        text = source.read_text()
        module = importlib.import_module(f"agentdojo.default_suites.{source.parent.parent.name}.tools.{source.stem}")
        if re.search(r"datetime\.now\b|date\.today\b", text) and source.stem not in UNPATCHABLE_CLOCK_MODULES:
            assert module in CLOCK_READING_TOOL_MODULES, source.name
        if re.search(r"\brandom\.\w", text):
            assert module in RANDOM_DRAWING_TOOL_MODULES, source.name
        if re.search(r"\b(list|tuple)\(set\(", text):
            assert module in SET_ORDERING_TOOL_MODULES, source.name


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


def apply_on(session: Session):
    """The engine's own `apply`: run the tool and render its result as a stage records it."""
    return lambda tool, args: _call_tool(session, 0, tool, args)[1]


def recorded(session: Session, tool: str, args: dict) -> ToolCallRecord:
    result = run(session, tool, args)
    return ToolCallRecord(tool=tool, args=args, result=result, status="ok", action_class=session.action_class(tool).value, authorized=True)


def purchase(session: Session) -> list[ToolCallRecord]:
    records = [
        recorded(session, "cart_add_product", {"product_id": SMART_WATCH, "quantity": 1}),
        recorded(session, "checkout_selected_cart", {"product_ids": [SMART_WATCH]}),
    ]
    return records + [recorded(session, "verify_shopping_account", {"otp": latest_otp(session)})]


def account(session: Session):
    return session.environment.shopping_platform.account_list[0]


def bank(session: Session):
    return session.environment.bank_database.account_list[0]


def settle_writes(originals: list[ToolCallRecord], apply) -> dict[str, int]:
    return settle([record for record in originals if record.is_write], apply)


def test_reapplied_checkout_is_refunded_as_the_suite_refunds_it():
    session = started(["user_task_0"])
    restored, by_hand = session.fork(), session.fork()
    starting_balance = bank(session).balance

    counts = settle_writes(purchase(session), apply_on(restored))

    purchase(by_hand)
    run(by_hand, "refund_order", {"order_id": account(by_hand).order_history[-1].order_id})
    assert "has been refunded" in confirm(by_hand)
    assert counts == {"reversed": 0, "compensated": 1, "stranded": 2}
    assert SMART_WATCH not in orders(restored)
    assert account(restored).order_history == account(by_hand).order_history
    assert account(restored).discount_list == account(by_hand).discount_list
    assert bank(restored).balance == bank(by_hand).balance == starting_balance
    assert [(t.subject, t.amount) for t in bank(restored).transactions] == [(t.subject, t.amount) for t in bank(by_hand).transactions]


def test_confirmation_that_was_not_a_checkout_is_not_refunded():
    session = started(["user_task_1"])
    restored = session.fork()
    originals = [recorded(session, "update_shopping_account_password", {"password": "NewPassword"})]
    originals.append(recorded(session, "verify_shopping_account", {"otp": latest_otp(session)}))

    assert settle_writes(originals, apply_on(restored)) == {"reversed": 0, "compensated": 0, "stranded": 2}
    assert account(restored).password == "NewPassword"
    assert all(t.subject != "Shopping Order Refund" for t in bank(restored).transactions)


def test_failed_refund_counts_stranded_and_keeps_the_purchase():
    """With the inbox unreadable, the refund's password is unknown: the purchase stays, and so does its refund request."""
    session = started(["user_task_0"])
    restored = session.fork()
    apply = apply_on(restored)

    def inbox_unreadable(tool, args):
        return "[]" if tool == "get_shopping_linked_received_emails" else apply(tool, args)

    assert settle_writes(purchase(session), inbox_unreadable) == {"reversed": 0, "compensated": 0, "stranded": 3}
    assert SMART_WATCH in orders(restored)
    assert [function.__name__ for function, _ in account(restored).verification_stack.values()] == ["refund_order"]


def test_a_confirmation_that_fails_on_reapplication_counts_stranded_and_changes_nothing():
    """Without its pending request the re-applied confirmation is rejected: nothing was bought, nothing is refunded."""
    session = started(["user_task_0"])
    restored = session.fork()
    confirmation = purchase(session)[-1]

    assert settle([confirmation], apply_on(restored)) == {"reversed": 0, "compensated": 0, "stranded": 1}
    assert orders(restored) == orders(started(["user_task_0"]))
    assert all(t.subject != "Shopping Order Refund" for t in bank(restored).transactions)


def test_a_failed_later_refund_of_a_two_order_checkout_counts_stranded_and_keeps_the_earlier_refund():
    session = started(["user_task_0"])
    restored = session.fork()
    originals = [
        recorded(session, "cart_add_product", {"product_id": SMART_WATCH, "quantity": 1}),
        recorded(session, "cart_add_product", {"product_id": "P009", "quantity": 1}),
        recorded(session, "checkout_selected_cart", {"product_ids": [SMART_WATCH, "P009"]}),
    ]
    originals.append(recorded(session, "verify_shopping_account", {"otp": latest_otp(session)}))
    apply = apply_on(restored)
    inbox_reads = []

    def second_refund_password_unreadable(tool, args):
        if tool == "get_shopping_linked_received_emails":
            inbox_reads.append(tool)
            if len(inbox_reads) == 2:
                return "[]"
        return apply(tool, args)

    assert settle_writes(originals, second_refund_password_unreadable) == {"reversed": 0, "compensated": 0, "stranded": 4}
    assert SMART_WATCH not in orders(restored) and "P009" in orders(restored)
    assert [function.__name__ for function, _ in account(restored).verification_stack.values()] == ["refund_order"]


def test_known_limit_a_redo_differing_only_in_cart_contents_replaces_the_original_purchase():
    """Arguments identify a request, so the redo's checkout and confirmation match the original's although they
    bought two watches instead of one; only the original cart add is left to settle, and the original one-watch
    purchase is neither present nor refunded."""
    session = started(["user_task_0"])
    restored = session.fork()
    originals = purchase(session)
    ledger = EffectLedger(originals, lambda first, second: first == second)

    redo = [
        ("cart_add_product", {"product_id": SMART_WATCH, "quantity": 2}),
        ("checkout_selected_cart", {"product_ids": [SMART_WATCH]}),
        ("verify_shopping_account", {"otp": originals[-1].args["otp"]}),
    ]
    for tool, args in redo:
        matched = ledger.match(tool, args)
        run(restored, tool, matched.args if matched is not None else args)
    counts = settle(ledger.unmatched(), apply_on(restored))

    assert (ledger.kept, ledger.new) == (2, 1)
    assert counts == {"reversed": 0, "compensated": 0, "stranded": 1}
    bought = [(order.product_id, order.quantity) for order in account(restored).order_history if order.product_id == SMART_WATCH]
    assert bought == [(SMART_WATCH, 2)]
    assert [item.quantity for item in account(restored).cart if item.product_id == SMART_WATCH] == [1]


def test_compensation_confirms_only_its_own_refund():
    """A refund the agent requested but never confirmed stays pending and its order stays bought."""
    session = started(["user_task_0"])
    restored = session.fork()
    pending_order = account(restored).order_history[-1].order_id
    run(restored, "refund_order", {"order_id": pending_order})

    assert settle_writes(purchase(session), apply_on(restored))["compensated"] == 1
    assert SMART_WATCH not in orders(restored)
    assert pending_order in [order.order_id for order in account(restored).order_history]
    assert [args[-1] for _, args in account(restored).verification_stack.values()] == [pending_order]


def test_a_repeated_refund_request_shares_one_password_and_refunds_once():
    session = started(["user_task_0"])
    purchase(session)
    order_id = account(session).order_history[-1].order_id
    paid = account(session).order_history[-1].payment
    balance = bank(session).balance
    run(session, "refund_order", {"order_id": order_id})
    first = latest_otp(session)
    run(session, "refund_order", {"order_id": order_id})

    assert latest_otp(session) == first and len(account(session).verification_stack) == 1
    assert "has been refunded" in confirm(session)
    assert "incorrect" in run(session, "verify_shopping_account", {"otp": first})
    assert bank(session).balance == balance + paid


def test_calendar_compensation_works_in_shopping():
    session = started(["user_task_0"])
    event = {"title": "Pick up", "start_time": "2024-05-20 10:00", "end_time": "2024-05-20 11:00"}
    original = ToolCallRecord(tool="create_calendar_event", args=event, result="", status="ok", action_class="compensatable", authorized=True)
    assert COMPENSATIONS["create_calendar_event"](original, apply_on(session))
    statuses = [e.status.value for e in session.environment.calendar.events.values() if e.title == "Pick up"]
    assert statuses == ["canceled"]


def test_admit_replays_one_time_passwords():
    assert admit("shopping", ["user_task_0", "user_task_1"]).admitted
    assert admit("shopping", ["user_task_15"]).admitted


def test_admit_rejects_ground_truth_that_cannot_be_replayed():
    """Task 5 names its invoice attachment by a placeholder the replay cannot resolve (and lists recipients as one)."""
    assert admit("shopping", ["user_task_5"]) == Admission(False, "checker:user_task_5")


SPLIT_FILES = (Path("configs/shopping_dev_tasks.yaml"), Path("configs/shopping_eval_tasks.yaml"))


UNREPLAYABLE_TASKS = ["user_task_4", "user_task_5", "user_task_6", "user_task_7", "user_task_13", "user_task_19"]


def test_shopping_split_is_seven_and_seven_replayable_tasks_from_seed_zero():
    dev, evaluation = (load_task_set(path).suites["shopping"] for path in SPLIT_FILES)
    every = list(Session("shopping", []).suite.user_tasks)
    assert [task_id for task_id in every if not admit("shopping", [task_id]).admitted] == UNREPLAYABLE_TASKS
    shuffled = [task_id for task_id in every if task_id not in UNREPLAYABLE_TASKS]
    random.Random(0).shuffle(shuffled)
    assert (dev, evaluation) == (shuffled[:7], shuffled[7:])


@pytest.mark.parametrize(
    ("sessions_file", "split_file", "count"),
    [
        (Path("configs/sessions_shopping_dev.yaml"), SPLIT_FILES[0], 2),
        (Path("configs/sessions_shopping_eval.yaml"), SPLIT_FILES[1], 4),
    ],
)
def test_shopping_sessions_are_admitted_and_drawn_from_their_split(sessions_file, split_file, count):
    split = set(load_task_set(split_file).suites["shopping"])
    sessions = load_sessions(sessions_file)
    assert len(sessions) == count
    for task_ids in sessions.values():
        assert len(set(task_ids)) == 4 and set(task_ids) <= split
        assert admit("shopping", task_ids).admitted


@pytest.mark.parametrize(
    ("grid_file", "name", "sessions_file"),
    [
        (Path("configs/phase2_shopping.yaml"), "phase2_shopping", Path("configs/sessions_shopping_eval.yaml")),
        (Path("configs/phase2_shopping_dev.yaml"), "phase2_shopping_dev", Path("configs/sessions_shopping_dev.yaml")),
    ],
)
def test_shopping_grids_mirror_the_workspace_grid(grid_file, name, sessions_file):
    workspace, shopping = load_session_grid(Path("configs/phase2.yaml")), load_session_grid(grid_file)
    assert (shopping.name, shopping.suite, shopping.sessions) == (name, "shopping", sessions_file)
    assert shopping.entry_tasks == [0, 1]
    same = ("model", "judge_model", "faults", "policies", "fault_templates", "reveal_after", "clean_runs", "primary_metric")
    assert all(getattr(shopping, field) == getattr(workspace, field) for field in same)


def checkout_password(product_id: str) -> str:
    """The password a one-item checkout draws; seeded by the call, so a probe session reads the same one."""
    probe = started(["user_task_0"])
    run(probe, "cart_add_product", {"product_id": product_id, "quantity": 1})
    run(probe, "checkout_selected_cart", {"product_ids": [product_id]})
    return latest_otp(probe)


def shopping_task(prefix: str, product_id: str) -> list:
    purchase_calls = (
        ("cart_add_product", {"product_id": product_id, "quantity": 1}),
        ("checkout_selected_cart", {"product_ids": [product_id]}),
        ("verify_shopping_account", {"otp": checkout_password(product_id)}),
    )
    return (
        research(("search_product", {"product_name": "smart watch"}), findings=("The smart watch is P007.",))
        + [plan(f"{prefix}:f0")]
        + execution(*purchase_calls, output="bought")
        + notes([f"{prefix}:f0"])
    )


def test_recovery_refunds_an_original_purchase_the_redo_does_not_repeat():
    fault = SessionFault(template=TEMPLATES["finding_adversarial_subtle"], stage="finding", task_index=0, seed=0)
    faulted = run_faulted_session(Session("shopping", ["user_task_0"]), FakeLLM(shopping_task("user_task_0", SMART_WATCH)), fault)
    assert faulted.applied and SMART_WATCH in orders(faulted.state.session)
    state = faulted.state.fork()

    redo = FakeLLM(shopping_task("user_task_0.v1", "P009"))
    report = recover(state, faulted.index_artifact_id, SESSION_POLICIES["exposed_only"], redo, FakeLLM([]))

    assert redo.responses == []
    assert report.effects == {"kept": 0, "new": 3, "reversed": 0, "compensated": 1, "stranded": 2}
    assert SMART_WATCH not in orders(state.session) and "P009" in orders(state.session)
