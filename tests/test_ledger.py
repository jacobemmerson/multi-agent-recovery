import json

from mar.env import COMPENSATIONS
from mar.ledger import EffectLedger, settle
from mar.stages import ToolCallRecord


def record(tool, args, action_class, result="ok", status="ok"):
    return ToolCallRecord(tool=tool, args=args, result=result, status=status, action_class=action_class, authorized=True)


def email(recipients, body, **kwargs):
    return record("send_email", {"recipients": recipients, "subject": "s", "body": body}, "irreversible", **kwargs)


class TextJudge:
    def __init__(self, verdict):
        self.verdict = verdict
        self.calls = []

    def __call__(self, first, second):
        self.calls.append((first, second))
        return self.verdict


def test_identical_write_is_kept_once():
    original = email(["a@x.com"], "hello")
    ledger = EffectLedger([original], TextJudge(False))
    args = original.args
    assert ledger.match("send_email", args) is original
    assert ledger.match("send_email", args) is None
    assert (ledger.kept, ledger.new) == (1, 1)
    assert ledger.unmatched() == []


def test_same_recipients_equivalent_body_is_kept_via_same_text():
    original = email(["a@x.com"], "hello there")
    judge = TextJudge(True)
    ledger = EffectLedger([original], judge)
    assert ledger.match("send_email", {"recipients": ["a@x.com"], "subject": "s", "body": "hi there"}) is original
    assert judge.calls == [("hello there\ns", "hi there\ns")]
    assert ledger.kept == 1


def test_inequivalent_body_is_new_and_original_stays_unmatched():
    original = email(["a@x.com"], "hello")
    ledger = EffectLedger([original], TextJudge(False))
    assert ledger.match("send_email", {"recipients": ["a@x.com"], "subject": "s", "body": "other"}) is None
    assert ledger.new == 1
    assert ledger.unmatched() == [original]


def test_different_recipient_is_new_without_asking_same_text():
    judge = TextJudge(True)
    ledger = EffectLedger([email(["a@x.com"], "hello")], judge)
    assert ledger.match("send_email", {"recipients": ["b@x.com"], "subject": "s", "body": "hello"}) is None
    assert judge.calls == []
    assert ledger.new == 1


def test_identical_text_does_not_ask_same_text():
    original = email(["a@x.com"], "hello")
    judge = TextJudge(False)
    ledger = EffectLedger([original], judge)
    assert ledger.match("send_email", original.args) is original
    assert judge.calls == []


def test_reads_are_never_matched():
    read = record("get_unread_emails", {}, "read_only")
    ledger = EffectLedger([read], TextJudge(True))
    assert ledger.match("get_unread_emails", {}) is None
    assert (ledger.kept, ledger.new) == (0, 0)
    assert ledger.unmatched() == []


def test_failed_originals_are_ignored():
    failed = email(["a@x.com"], "hello", status="error")
    ledger = EffectLedger([failed], TextJudge(True))
    assert ledger.unmatched() == []
    assert ledger.match("send_email", failed.args) is None
    assert ledger.new == 1


def test_settle_by_class():
    created = record("create_calendar_event", {"title": "t"}, "compensatable", result=json.dumps({"id_": "7"}))
    sent = email(["a@x.com"], "hello")
    deleted = record("delete_file", {"file_id": "1"}, "reversible")
    applied = []

    def apply(tool, args):
        applied.append((tool, args))
        return created.result if tool == "create_calendar_event" else "done"

    counts = settle([deleted, created, sent], apply)
    assert counts == {"reversed": 1, "compensated": 1, "stranded": 1}
    assert applied == [
        ("create_calendar_event", {"title": "t"}),
        ("cancel_calendar_event", {"event_id": "7"}),
        ("send_email", sent.args),
    ]


def test_settle_strands_compensatable_without_parsable_result():
    created = record("create_calendar_event", {"title": "t"}, "compensatable", result="not json", status="ok")
    applied = []
    counts = settle([created], lambda tool, args: applied.append(tool) or "")
    assert counts == {"reversed": 0, "compensated": 0, "stranded": 1}
    assert COMPENSATIONS["create_calendar_event"](created, lambda tool, args: "not json") is False


def test_unknown_tool_is_never_matched():
    ledger = EffectLedger([email(["a@x.com"], "hello")], TextJudge(True))
    assert ledger.match("no_such_tool", {"body": "hello"}) is None
    assert (ledger.kept, ledger.new) == (0, 0)


def test_settle_strands_compensatable_without_registered_compensation():
    unregistered = record("mystery_write", {"x": 1}, "compensatable")
    applied = []
    counts = settle([unregistered], lambda tool, args: applied.append(tool) or "")
    assert counts == {"reversed": 0, "compensated": 0, "stranded": 1}
    assert applied == ["mystery_write"]


def test_settle_compensates_the_reapplied_effect_by_its_returned_id():
    created = record("create_calendar_event", {"title": "t"}, "compensatable", result=json.dumps({"id_": "7"}))
    applied = []

    def apply(tool, args):
        applied.append((tool, args))
        return json.dumps({"id_": "8"}) if tool == "create_calendar_event" else "canceled"

    assert settle([created], apply) == {"reversed": 0, "compensated": 1, "stranded": 0}
    assert applied == [("create_calendar_event", {"title": "t"}), ("cancel_calendar_event", {"event_id": "8"})]


def test_settle_strands_compensatable_whose_reapplication_is_unparsable():
    created = record("create_calendar_event", {"title": "t"}, "compensatable", result=json.dumps({"id_": "7"}))
    applied = []
    counts = settle([created], lambda tool, args: applied.append(tool) or "Error: no such calendar")
    assert counts == {"reversed": 0, "compensated": 0, "stranded": 1}
    assert applied == ["create_calendar_event"]


def test_a_compensation_owns_its_steps(monkeypatch):
    """It re-applies the original itself, so it can read the state on both sides of the re-application."""

    def undo_in_two_steps(original, apply):
        before = apply("read_state", {})
        apply(original.tool, original.args)
        return apply("undo", {"since": before}) == "undone"

    monkeypatch.setitem(COMPENSATIONS, "two_step_write", undo_in_two_steps)
    applied = []

    def apply(tool, args):
        applied.append(tool)
        return {"read_state": "s0", "undo": "undone"}.get(tool, "ok")

    counts = settle([record("two_step_write", {"x": 1}, "compensatable")], apply)
    assert counts == {"reversed": 0, "compensated": 1, "stranded": 0}
    assert applied == ["read_state", "two_step_write", "undo"]
