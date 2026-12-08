import pandas as pd
import pytest

from mar import cells
from mar.cells import cleared_stages, hide_versions, key_path, score_hand_label_file
from mar.cli import main
from mar.metrics import KEY_COLUMNS, SHEET_COLUMNS, score_hand_labels, stratified_sample
from tests.test_cells import StageEcho, config_file, run_grid

ASSAY = ["assay_fresh", "assay_revision"]


def candidate(policy: str, kind: str, number: int = 0) -> dict:
    return {"policy": policy, "kind": kind, "stage_key": f"t{number}:{kind}"}


def pool() -> list[dict]:
    return [candidate(policy, kind, number) for policy in ASSAY for kind in ("research", "planning", "execution", "notes") for number in range(6)]


def test_sample_is_even_across_policies_and_kinds_without_replacement():
    sample = stratified_sample(pool(), 16, seed=0)
    keys = [(row["policy"], row["kind"], row["stage_key"]) for row in sample]
    assert len(keys) == len(set(keys)) == 16
    counts = pd.Series([(row["policy"], row["kind"]) for row in sample]).value_counts()
    assert set(counts) == {2} and len(counts) == 8


def test_policies_are_balanced_first_then_kinds_within_each_policy():
    pool = [candidate("assay_fresh", kind, number) for kind in ("research", "planning", "execution") for number in range(6)]
    pool += [candidate("assay_revision", "notes", number) for number in range(20)]
    for seed in range(5):
        sample = stratified_sample(pool, 8, seed=seed)
        fresh = [row["kind"] for row in sample if row["policy"] == "assay_fresh"]
        assert len(fresh) == 4 and sum(row["policy"] == "assay_revision" for row in sample) == 4
        assert set(fresh) == {"research", "planning", "execution"} and max(map(fresh.count, set(fresh))) == 2


def test_a_policy_with_few_stages_gives_its_share_to_the_other():
    pool = [candidate("assay_fresh", "notes")] * 1 + [candidate("assay_revision", "notes", number) for number in range(10)]
    pool[0]["stage_key"] = "only"
    sample = stratified_sample(pool, 6, seed=0)
    assert len(sample) == 6 and sum(row["policy"] == "assay_fresh" for row in sample) == 1


def test_sample_is_uneven_by_one_at_most_and_seeded():
    sample = stratified_sample(pool(), 11, seed=3)
    per_policy = pd.Series([row["policy"] for row in sample]).value_counts()
    assert abs(per_policy["assay_fresh"] - per_policy["assay_revision"]) <= 1
    assert sample == stratified_sample(pool(), 11, seed=3) and sample != stratified_sample(pool(), 11, seed=4)


def test_a_thin_stratum_gives_the_others_its_share():
    thin = [candidate("assay_fresh", "notes")] + [candidate("assay_revision", "research", number) for number in range(9)]
    assert len(stratified_sample(thin, 6, seed=0)) == 6
    assert sum(row["policy"] == "assay_fresh" for row in stratified_sample(thin, 6, seed=0)) == 1


def test_fewer_candidates_than_n_returns_all_and_none_returns_none():
    assert len(stratified_sample(pool()[:5], 40, seed=0)) == 5
    assert stratified_sample([], 40, seed=0) == []


def labelled(twin_labels: list[str], hand_labels: list[str], policies=None, kinds=None) -> pd.DataFrame:
    count = len(hand_labels)
    return pd.DataFrame({
        "twin_label": twin_labels, "hand_label": hand_labels,
        "policy": policies or ["assay_fresh"] * count, "kind": kinds or ["research"] * count,
    })


def test_score_counts_false_clears_by_policy_and_kind_and_the_secondary_agreement():
    score = score_hand_labels(labelled(
        ["same", "same", "differs", "same"], ["same", "differs", "differs", "differs"],
        policies=["assay_fresh", "assay_fresh", "assay_revision", "assay_revision"],
        kinds=["research", "notes", "notes", "planning"],
    ))
    assert score["labelled"] == 4 and score["unlabelled"] == 0
    assert score["false_clears"] == 3 and score["false_clear_share"] == 0.75
    assert score["by_policy"] == {"assay_fresh": (1, 2), "assay_revision": (2, 2)}
    assert score["by_kind"] == {"notes": (2, 2), "planning": (1, 1), "research": (0, 1)}
    assert score["twin_agreed"] == 2 and score["twin_agreement"] == 0.5


def test_score_skips_rows_without_a_hand_label_and_rejects_other_values():
    score = score_hand_labels(labelled(["same", "same", "differs"], ["same", "", " "]))
    assert score["labelled"] == 1 and score["unlabelled"] == 2 and score["false_clears"] == 0 and score["false_clear_share"] == 0.0
    with pytest.raises(ValueError, match="maybe"):
        score_hand_labels(labelled(["same"], ["maybe"]))


def test_score_of_nothing_labelled_has_no_shares():
    score = score_hand_labels(labelled(["same"], [""]))
    assert score["false_clear_share"] is None and score["twin_agreement"] is None and score["by_policy"] == {}


def assay_grid(tmp_path, **echo):
    path = config_file(tmp_path, policies=ASSAY, faults=["finding_adversarial_subtle", "false_alarm"])
    run_grid(path, tmp_path / "runs", resume=False, workers=1, llm=StageEcho(), judge=StageEcho(**echo))
    return tmp_path / "runs/grid"


def test_cleared_stages_reads_original_and_redone_text_and_label(tmp_path):
    rows = cleared_stages(assay_grid(tmp_path))
    assert rows and {row["policy"] for row in rows} <= set(ASSAY)
    row = next(row for row in rows if row["policy"] == "assay_fresh")
    assert {"session_id", "cell_id", "policy", "stage_key", "kind", "task_prompt", "original_text", "redone_text", "twin_label"} == set(row)
    assert row["session_id"] == "s0" and row["cell_id"].startswith("s0-") and row["twin_label"] in ("same", "differs")
    assert row["task_prompt"] and row["original_text"] and row["redone_text"]
    assert row["stage_key"].endswith(row["kind"])


def test_cleared_stages_skips_stages_that_were_replaced(tmp_path):
    cleared = cleared_stages(assay_grid(tmp_path))
    (tmp_path / "other").mkdir()
    replaced = cleared_stages(assay_grid(tmp_path / "other", same=False))
    assert len(cleared) > len(replaced)


def export(tmp_path, capsys, n="1000", seed="0"):
    grid = assay_grid(tmp_path)
    out = tmp_path / "labels.csv"
    main(["cells", "sample-cleared", "--runs-dir", str(grid), "--n", n, "--seed", seed, "--out", str(out)])
    capsys.readouterr()
    return grid, out


def read(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


def test_sheet_shows_only_the_prompt_the_two_texts_and_an_empty_label(tmp_path, capsys):
    _, out = export(tmp_path, capsys)
    sheet, key = read(out), read(key_path(out))
    assert key_path(out) == tmp_path / "labels.key.csv"
    assert list(sheet.columns) == list(SHEET_COLUMNS) and list(key.columns) == list(KEY_COLUMNS)
    assert (sheet["hand_label"] == "").all() and sheet["row_id"].is_unique and list(sheet["row_id"]) == list(key["row_id"])
    raw = out.read_text()
    hidden = set(key["policy"]) | set(key["cell_id"]) | set(key["stage_key"]) | {"twin_label", "original_side", "assay_"}
    assert not any(value in raw for value in hidden)
    assert not sheet[["task_prompt", "text_left", "text_right"]].apply(lambda column: column.str.contains(r"\.v\d+:")).any().any()


def test_key_says_which_side_is_the_original_and_sides_are_randomised_and_seeded(tmp_path, capsys):
    grid, out = export(tmp_path, capsys)
    sheet, key = read(out), read(key_path(out))
    truth = {(row["cell_id"], row["policy"], row["stage_key"]): row for row in cleared_stages(grid)}
    for sheet_row, key_row in zip(sheet.to_dict("records"), key.to_dict("records")):
        source = truth[(key_row["cell_id"], key_row["policy"], key_row["stage_key"])]
        original, redone = ("text_left", "text_right") if key_row["original_side"] == "left" else ("text_right", "text_left")
        assert sheet_row[original] == hide_versions(source["original_text"])
        assert sheet_row[redone] == hide_versions(source["redone_text"])
        assert key_row["twin_label"] == source["twin_label"]
    assert set(key["original_side"]) == {"left", "right"}
    export(tmp_path, capsys)
    assert read(key_path(out)).equals(key)


def test_score_labels_joins_the_sheet_to_the_key_and_prints_false_clears_before_agreement(tmp_path, capsys):
    _, out = export(tmp_path, capsys, n="3")
    sheet, key = read(out), read(key_path(out))
    sheet.loc[0, "hand_label"] = "differs"
    sheet.loc[1, "hand_label"] = key.loc[1, "twin_label"]
    sheet.to_csv(out, index=False)
    main(["cells", "score-labels", str(out), "--key", str(key_path(out))])
    printed = capsys.readouterr().out
    assert "labelled 2, unlabelled 1" in printed and "false clears (judged differs): 1 of 2" in printed
    assert "by policy" in printed and "by stage kind" in printed
    assert printed.index("false clears") < printed.index("by policy") < printed.index("by stage kind") < printed.index("secondary")
    assert printed.index("secondary") < printed.index("twin_label")


def test_sample_cleared_with_fewer_than_n_exports_all_and_says_so(tmp_path, capsys):
    grid = assay_grid(tmp_path)
    total = len(cleared_stages(grid))
    out = tmp_path / "labels.csv"
    main(["cells", "sample-cleared", "--runs-dir", str(grid), "--n", "1000", "--out", str(out)])
    assert f"only {total} cleared stages available" in capsys.readouterr().out
    assert len(read(out)) == len(read(key_path(out))) == total


def test_score_labels_of_an_empty_sheet_labels_nothing(tmp_path):
    sheet, key = tmp_path / "s.csv", tmp_path / "s.key.csv"
    pd.DataFrame(columns=list(SHEET_COLUMNS)).to_csv(sheet, index=False)
    pd.DataFrame(columns=list(KEY_COLUMNS)).to_csv(key, index=False)
    assert score_hand_label_file(sheet, key)["labelled"] == 0


def test_a_sheet_row_missing_from_the_key_is_an_error(tmp_path):
    sheet, key = tmp_path / "s.csv", tmp_path / "s.key.csv"
    pd.DataFrame([{"row_id": "r000", "task_prompt": "", "text_left": "", "text_right": "", "hand_label": "same"}]).to_csv(sheet, index=False)
    pd.DataFrame(columns=list(KEY_COLUMNS)).to_csv(key, index=False)
    with pytest.raises(ValueError, match="r000"):
        score_hand_label_file(sheet, key)


def test_hide_versions_strips_only_the_marker_inside_artifact_ids():
    assert hide_versions("1. email them (cites: user_task_1.v1:f2, t0.v12:f0)") == "1. email them (cites: user_task_1:f2, t0:f0)"
    untouched = "version 2.v of v1.2, write to ana.v1@example.com: now"
    assert hide_versions(untouched) == untouched


def planning_stage(redone_text: str) -> dict:
    return {
        "session_id": "s0", "cell_id": "c", "policy": "assay_fresh", "stage_key": "t0:planning", "kind": "planning",
        "task_prompt": "p", "original_text": "1. email them (cites: user_task_1:f2)", "redone_text": redone_text, "twin_label": "same",
    }


def test_a_versioned_citation_in_the_redone_text_does_not_reach_the_sheet(tmp_path, monkeypatch):
    redone = "1. email them (cites: user_task_1.v1:f2)"
    monkeypatch.setattr(cells, "cleared_stages", lambda grid: [planning_stage(redone)])
    out = tmp_path / "labels.csv"
    cells.sample_cleared(tmp_path, 5, 0, out)
    sheet, key = read(out), read(key_path(out))
    assert ".v1" not in out.read_text()
    assert sheet.loc[0, "text_left"] == sheet.loc[0, "text_right"] == "1. email them (cites: user_task_1:f2)"
    assert key.loc[0, "twin_label"] == "same"


def test_score_labels_rejects_a_key_with_a_repeated_row_id(tmp_path):
    sheet, key = tmp_path / "s.csv", tmp_path / "s.key.csv"
    pd.DataFrame([{"row_id": "r000", "task_prompt": "", "text_left": "", "text_right": "", "hand_label": "same"}]).to_csv(sheet, index=False)
    pd.DataFrame([{name: "r000" if name == "row_id" else "x" for name in KEY_COLUMNS}] * 2).to_csv(key, index=False)
    with pytest.raises(ValueError, match="r000"):
        score_hand_label_file(sheet, key)
