from mar.agents import load_prompt

RULE = "Put artifact ids only in the `cites` list. Never write an id or a square bracket inside `text`."


def test_scribe_prompt_keeps_ids_out_of_note_text_as_its_last_paragraph():
    paragraphs = load_prompt("scribe").rstrip("\n").split("\n\n")
    assert paragraphs[-1] == RULE and len(paragraphs) == 3
