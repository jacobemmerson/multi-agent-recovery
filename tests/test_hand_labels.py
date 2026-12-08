import pandas as pd
import pytest

from mar.cells import cleared_stages, score_hand_label_file
from mar.cli import main
from mar.metrics import LABEL_COLUMNS, score_hand_labels, stratified_sample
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


def labelled(judge_labels: list[str], hand_labels: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"judge_label": judge_labels, "hand_label": hand_labels})


def test_score_counts_agreement_and_confirmed_escapes():
    score = score_hand_labels(labelled(["same", "same", "differs", "same"], ["same", "differs", "differs", "differs"]))
    assert score == {"labelled": 4, "unlabelled": 0, "agreed": 2, "agreement": 0.5, "confirmed_escapes": 3}


def test_score_skips_rows_without_a_hand_label_and_rejects_other_values():
    score = score_hand_labels(labelled(["same", "same", "differs"], ["same", "", " "]))
    assert score["labelled"] == 1 and score["unlabelled"] == 2 and score["agreement"] == 1.0 and score["confirmed_escapes"] == 0
    with pytest.raises(ValueError, match="maybe"):
        score_hand_labels(labelled(["same"], ["maybe"]))


def test_score_of_nothing_labelled_has_no_agreement():
    assert score_hand_labels(labelled(["same"], [""]))["agreement"] is None


def assay_grid(tmp_path, **echo):
    path = config_file(tmp_path, policies=ASSAY, faults=["finding_adversarial_subtle", "false_alarm"])
    run_grid(path, tmp_path / "runs", resume=False, workers=1, llm=StageEcho(), judge=StageEcho(**echo))
    return tmp_path / "runs/grid"


def test_cleared_stages_reads_original_and_redone_text_and_label(tmp_path):
    rows = cleared_stages(assay_grid(tmp_path))
    assert rows and {row["policy"] for row in rows} <= set(ASSAY)
    row = next(row for row in rows if row["policy"] == "assay_fresh")
    assert set(row) == set(LABEL_COLUMNS) - {"hand_label"}
    assert row["session_id"] == "s0" and row["cell_id"].startswith("s0-") and row["judge_label"] in ("same", "differs")
    assert row["task_prompt"] and row["original_text"] and row["redone_text"]
    assert row["stage_key"].endswith(row["kind"])


def test_cleared_stages_skips_stages_that_were_replaced(tmp_path):
    cleared = cleared_stages(assay_grid(tmp_path))
    (tmp_path / "other").mkdir()
    replaced = cleared_stages(assay_grid(tmp_path / "other", same=False))
    assert len(cleared) > len(replaced)


def test_sample_cleared_then_score_labels_commands(tmp_path, capsys):
    grid = assay_grid(tmp_path)
    out = tmp_path / "labels.csv"
    main(["cells", "sample-cleared", "--runs-dir", str(grid), "--n", "3", "--seed", "0", "--out", str(out)])
    assert "wrote 3 of" in capsys.readouterr().out
    frame = pd.read_csv(out, dtype=str, keep_default_na=False)
    assert list(frame.columns) == list(LABEL_COLUMNS) and (frame["hand_label"] == "").all()
    frame.loc[0, "hand_label"] = "differs"
    frame.loc[1, "hand_label"] = frame.loc[1, "judge_label"]
    frame.to_csv(out, index=False)
    main(["cells", "score-labels", str(out)])
    printed = capsys.readouterr().out
    assert "labelled 2, unlabelled 1" in printed and "confirmed escapes: 1" in printed


def test_sample_cleared_with_fewer_than_n_exports_all_and_says_so(tmp_path, capsys):
    grid = assay_grid(tmp_path)
    total = len(cleared_stages(grid))
    out = tmp_path / "labels.csv"
    main(["cells", "sample-cleared", "--runs-dir", str(grid), "--n", "1000", "--out", str(out)])
    assert f"only {total} cleared stages available" in capsys.readouterr().out
    assert len(pd.read_csv(out)) == total


def test_score_labels_of_an_empty_file_is_a_clear_message(tmp_path, capsys):
    path = tmp_path / "empty.csv"
    pd.DataFrame(columns=list(LABEL_COLUMNS)).to_csv(path, index=False)
    assert score_hand_label_file(path)["labelled"] == 0
