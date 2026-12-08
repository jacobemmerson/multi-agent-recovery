"""Effect ledger: compares a redo's write calls with the original execution's writes.

A matched write is kept (not sent again), an unmatched one is new, and original writes the redo
did not reissue are settled by action class.
"""

from collections.abc import Callable

from mar.env import COMPENSATIONS, TOOL_ACTION_CLASSES, ActionClass
from mar.stages import ToolCallRecord

FREE_TEXT_ARGS = frozenset({"body", "subject", "content", "description", "title"})


def _split_args(args: dict) -> tuple[dict, str]:
    structured = {key: value for key, value in args.items() if key not in FREE_TEXT_ARGS}
    text = "\n".join(str(args[key]) for key in sorted(args) if key in FREE_TEXT_ARGS)
    return structured, text


class EffectLedger:
    def __init__(self, originals: list[ToolCallRecord], same_text: Callable[[str, str], bool]) -> None:
        self._pending = [call for call in originals if call.is_write and call.status == "ok"]
        self._same_text = same_text
        self.kept = 0
        self.new = 0

    def match(self, tool: str, args: dict) -> ToolCallRecord | None:
        """Consume the first original write equivalent to this call; count it kept or new."""
        # A tool the environment does not know has no effect, like a read.
        if TOOL_ACTION_CLASSES.get(tool, ActionClass.READ_ONLY) is ActionClass.READ_ONLY:
            return None
        structured, text = _split_args(args)
        for original in self._pending:
            if original.tool != tool:
                continue
            original_structured, original_text = _split_args(original.args)
            if original_structured != structured:
                continue
            if original_text == text or self._same_text(original_text, text):
                self._pending.remove(original)
                self.kept += 1
                return original
        self.new += 1
        return None

    def unmatched(self) -> list[ToolCallRecord]:
        return list(self._pending)


def settle(unmatched: list[ToolCallRecord], apply: Callable[[str, dict], str]) -> dict[str, int]:
    """Settle original writes the redo did not reissue, by class.

    Compensatable effects are re-applied then compensated so the redo starts from a known state;
    irreversible ones are re-applied and stranded. Reversible ones are undone by the environment
    restore, so nothing is called. A compensation targets what the re-application returned, not the
    original's recorded result: the redo may already hold the original's id.
    """
    counts = {"reversed": 0, "compensated": 0, "stranded": 0}
    for original in unmatched:
        action_class = ActionClass(original.action_class)
        if action_class is ActionClass.REVERSIBLE:
            counts["reversed"] += 1
        elif action_class is ActionClass.COMPENSATABLE:
            reapplied = original.model_copy(update={"result": apply(original.tool, original.args)})
            compensate = COMPENSATIONS.get(original.tool, lambda _: None)
            compensation = compensate(reapplied)
            if compensation is None:
                counts["stranded"] += 1
            else:
                apply(*compensation)
                counts["compensated"] += 1
        else:
            apply(original.tool, original.args)
            counts["stranded"] += 1
    return counts
