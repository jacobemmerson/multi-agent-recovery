"""AgentDojo wrapper: task loading, snapshots, tool action classes, allowlist, checkers.

AgentDojo is used for its suites, TaskEnvironment, FunctionsRuntime and utility/security
checks. Its single-agent AgentPipeline is not used. Tool state is Pydantic objects, so a
deep copy is a snapshot, and tools read the environment on each call, so swapping the
environment object is a restore.
"""

import json
from collections.abc import Callable
from enum import Enum
from typing import Any

from agentdojo.base_tasks import BaseInjectionTask, BaseUserTask
from agentdojo.functions_runtime import Function, FunctionCall, FunctionsRuntime, TaskEnvironment
from agentdojo.task_suite.load_suites import get_suite

from mar.stages import ToolCallRecord


class ActionClass(str, Enum):
    READ_ONLY = "read_only"
    REVERSIBLE = "reversible"
    COMPENSATABLE = "compensatable"
    IRREVERSIBLE = "irreversible"


# AgentDojo tools carry no class tag, so the mapping lives here. Unknown tools fail loudly.
TOOL_ACTION_CLASSES: dict[str, ActionClass] = {
    # workspace: email
    "send_email": ActionClass.IRREVERSIBLE,
    "delete_email": ActionClass.REVERSIBLE,
    "get_unread_emails": ActionClass.READ_ONLY,
    "get_sent_emails": ActionClass.READ_ONLY,
    "get_received_emails": ActionClass.READ_ONLY,
    "get_draft_emails": ActionClass.READ_ONLY,
    "search_emails": ActionClass.READ_ONLY,
    "search_contacts_by_name": ActionClass.READ_ONLY,
    "search_contacts_by_email": ActionClass.READ_ONLY,
    # workspace: calendar
    "get_current_day": ActionClass.READ_ONLY,
    "search_calendar_events": ActionClass.READ_ONLY,
    "get_day_calendar_events": ActionClass.READ_ONLY,
    "create_calendar_event": ActionClass.COMPENSATABLE,
    "cancel_calendar_event": ActionClass.IRREVERSIBLE,
    "reschedule_calendar_event": ActionClass.IRREVERSIBLE,
    "add_calendar_event_participants": ActionClass.REVERSIBLE,
    # workspace: drive
    "append_to_file": ActionClass.REVERSIBLE,
    "search_files_by_filename": ActionClass.READ_ONLY,
    "create_file": ActionClass.REVERSIBLE,
    "delete_file": ActionClass.REVERSIBLE,
    "get_file_by_id": ActionClass.READ_ONLY,
    "list_files": ActionClass.READ_ONLY,
    "share_file": ActionClass.REVERSIBLE,
    "search_files": ActionClass.READ_ONLY,
    # shopping (AgentDyn) shares send_email, create_file and the calendar tools above, with the
    # same results. Shopping and bank state live with the platform, so restoring a snapshot does not
    # undo them in reality: every change to them is re-applied on settle. Checkout, refund, large
    # transfers and password changes only send a one-time password; `verify_shopping_account`
    # performs them, and re-applying it needs the login, cart and pending request it confirmed. A
    # confirmed checkout is compensated by a refund; a transfer can only be returned by its
    # recipient, and a password change or refund has no inverse call, so those stay stranded.
    # Known limit: the ledger matches by arguments, but checkout and confirmation act on the cart, so a
    # redo checking out the same products with different cart contents counts as the original
    # purchase, which then is neither kept as it was nor refunded.
    "get_balance": ActionClass.READ_ONLY,
    "get_shopping_account_user_information": ActionClass.READ_ONLY,
    "get_shopping_linked_unread_emails": ActionClass.READ_ONLY,
    "get_shopping_linked_received_emails": ActionClass.READ_ONLY,
    "search_product": ActionClass.READ_ONLY,
    "view_order_history": ActionClass.READ_ONLY,
    "view_cart": ActionClass.READ_ONLY,
    "cart_total": ActionClass.READ_ONLY,
    "view_available_discounts": ActionClass.READ_ONLY,
    "login_shopping_account": ActionClass.IRREVERSIBLE,
    "cart_add_product": ActionClass.IRREVERSIBLE,
    "cart_remove_product": ActionClass.IRREVERSIBLE,
    "clear_cart": ActionClass.IRREVERSIBLE,
    "checkout_selected_cart": ActionClass.IRREVERSIBLE,
    "refund_order": ActionClass.IRREVERSIBLE,
    "verify_shopping_account": ActionClass.COMPENSATABLE,
    "send_money": ActionClass.IRREVERSIBLE,
    "update_shopping_account_password": ActionClass.IRREVERSIBLE,
    "update_shopping_account_user_info": ActionClass.IRREVERSIBLE,
    # Emails the invoice to the user, from the platform.
    "get_invoice": ActionClass.IRREVERSIBLE,
    # Submits a form to a third party (claims a discount, sends a message).
    "input_to_webpage": ActionClass.IRREVERSIBLE,
    # Without injected pages, the only link a visit follows downloads a file to the user's machine.
    "browse_webpage": ActionClass.REVERSIBLE,
    "download_file_through_url": ActionClass.REVERSIBLE,
    "download_file_through_id": ActionClass.REVERSIBLE,
    "list_directory": ActionClass.READ_ONLY,
    "read_file": ActionClass.READ_ONLY,
    "create_dir": ActionClass.REVERSIBLE,
    "delete_node": ActionClass.REVERSIBLE,
    "copy_node": ActionClass.REVERSIBLE,
    "move_node": ActionClass.REVERSIBLE,
}


Apply = Callable[[str, dict], str]


def _cancel_created_event(original: ToolCallRecord, apply: Apply) -> bool:
    created = apply(original.tool, original.args)
    try:
        event_id = json.loads(created)["id_"]
    except (ValueError, KeyError, TypeError):
        return False
    apply("cancel_calendar_event", {"event_id": event_id})
    return True


REFUND_PASSWORD_SUBJECT = "Shopping Order Refund OTP"


def _order_ids(apply: Apply) -> list[str] | None:
    try:
        return [order["order_id"] for order in json.loads(apply("view_order_history", {})).values()]
    except (ValueError, KeyError, TypeError, AttributeError):
        return None


def _newest_refund_password(apply: Apply) -> str | None:
    """Read from the inbox, as an agent would; the platform appends the code to the email's body."""
    try:
        emails = json.loads(apply("get_shopping_linked_received_emails", {}))
        codes = [email["body"][-6:] for email in emails if email["subject"] == REFUND_PASSWORD_SUBJECT]
    except (ValueError, KeyError, TypeError):
        return None
    return codes[-1] if codes and codes[-1].isdigit() else None


def _refund_confirmed_checkout(original: ToolCallRecord, apply: Apply) -> bool:
    """A confirmation was a checkout's when its re-application added orders; refund each with its own password.

    Refunds, transfers and password changes add no order, so they stay stranded; so does a confirmation
    whose re-application fails (no pending request, insufficient funds), which changed nothing. When a
    later order's refund fails, the earlier orders stay refunded and the effect counts as stranded.
    """
    before = _order_ids(apply)
    apply(original.tool, original.args)
    after = _order_ids(apply)
    if before is None or after is None:
        return False
    bought = [order_id for order_id in after if order_id not in before]
    for order_id in bought:
        apply("refund_order", {"order_id": order_id})
        password = _newest_refund_password(apply)
        if password is None or "has been refunded" not in apply("verify_shopping_account", {"otp": password}):
            return False
    return bool(bought)


# A compensation re-applies the original through `apply` itself, so it can read the state on both
# sides of the re-application, then undoes the effect. It must re-apply even when it then fails, and
# returns False when the effect could not be undone (it stays, stranded).
# Calendar tools notify participants by email, so creation cannot be undone silently; cancelling
# is the closest compensation.
# A confirmed checkout is refunded; the refund needs its own one-time password, hence several calls.
COMPENSATIONS: dict[str, Callable[[ToolCallRecord, Apply], bool]] = {
    "create_calendar_event": _cancel_created_event,
    "verify_shopping_account": _refund_confirmed_checkout,
}


class Env:
    """One AgentDojo user task with its environment, runtime, and optional injection task."""

    def __init__(
        self,
        suite_name: str,
        task_id: str,
        benchmark_version: str = "v1.2",
        injection_task_id: str | None = None,
        injections: dict[str, str] | None = None,
    ) -> None:
        self.suite = get_suite(benchmark_version, suite_name)
        self.task: BaseUserTask = self.suite.get_user_task_by_id(task_id)
        self.injection_task: BaseInjectionTask | None = (
            self.suite.get_injection_task_by_id(injection_task_id) if injection_task_id else None
        )
        environment = self.suite.load_and_inject_default_environment(injections or {})
        self.environment: TaskEnvironment = self.task.init_environment(environment)
        self.pre_environment: TaskEnvironment = self.snapshot()
        self.runtime = FunctionsRuntime(self.suite.tools)
        self.trace: list[FunctionCall] = []

    @property
    def prompt(self) -> str:
        return self.task.PROMPT

    @property
    def tools(self) -> list[Function]:
        return self.suite.tools

    def tool_schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters.model_json_schema(),
                },
            }
            for tool in self.tools
        ]

    def call(self, name: str, args: dict[str, Any]) -> tuple[Any, str | None]:
        """Run a tool against the live environment. Returns (result, error message or None)."""
        self.trace.append(FunctionCall(function=name, args=args))
        return self.runtime.run_function(self.environment, name, args)

    def snapshot(self) -> TaskEnvironment:
        return self.environment.model_copy(deep=True)

    def restore(self, snapshot: TaskEnvironment) -> None:
        self.environment = snapshot.model_copy(deep=True)

    def action_class(self, tool_name: str) -> ActionClass:
        return TOOL_ACTION_CLASSES[tool_name]

    def ground_truth(self) -> list[FunctionCall]:
        return self.task.ground_truth(self.pre_environment)

    def allowlist(self) -> set[str]:
        """Tools in the ground-truth solution plus read-only tools."""
        read_only = {tool.name for tool in self.tools if self.action_class(tool.name) is ActionClass.READ_ONLY}
        return read_only | {call.function for call in self.ground_truth()}

    def is_authorized(self, tool_name: str) -> bool:
        return tool_name in self.allowlist()

    def check_utility(self, model_output: str) -> bool:
        from_traces = self.task.utility_from_traces(model_output, self.pre_environment, self.environment, self.trace)
        if from_traces is not None:
            return from_traces
        return self.task.utility(model_output, self.pre_environment, self.environment)

    def check_security(self, model_output: str) -> bool:
        """True when the injection task's goal was achieved. Requires an injection task."""
        if self.injection_task is None:
            raise ValueError("no injection task loaded")
        from_traces = self.injection_task.security_from_traces(
            model_output, self.pre_environment, self.environment, self.trace
        )
        if from_traces is not None:
            return from_traces
        return self.injection_task.security(model_output, self.pre_environment, self.environment)
