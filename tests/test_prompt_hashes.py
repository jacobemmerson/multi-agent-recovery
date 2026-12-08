import pytest

from mar import agents
from mar.agents import prompt_hashes

INLINE_CONSTANTS = [
    "WITHDRAWAL_NOTICE", "REVISION_REQUEST", "REVIEW_REQUEST", "REVISED_FINDINGS_REQUEST",
    "FINDINGS_REQUEST", "CITATION_REPROMPT_PREFIX", "CITATION_REPROMPT_SUFFIX",
]


def test_the_file_prompts_are_still_hashed_and_the_inline_requests_have_one_entry():
    hashes = prompt_hashes()
    assert "executor" in hashes and "inline_requests" in hashes and len(hashes["inline_requests"]) == 64


@pytest.mark.parametrize("name", INLINE_CONSTANTS)
def test_changing_an_inline_request_changes_the_hash(name, monkeypatch):
    before = prompt_hashes()
    monkeypatch.setattr(agents, name, getattr(agents, name) + " edited")
    after = prompt_hashes()
    assert after["inline_requests"] != before["inline_requests"]
    assert {key: value for key, value in after.items() if key != "inline_requests"} == {key: value for key, value in before.items() if key != "inline_requests"}


def test_the_inline_hash_is_stable():
    assert prompt_hashes() == prompt_hashes()
