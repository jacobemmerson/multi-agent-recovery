"""Phase 2 tables from grid directories: policy comparison, faults, false alarms, notice control, delay,
complexity counts and the break-even inputs, as Markdown and LaTeX.

Usage: python scripts/phase2_tables.py --grid runs/phase2_eval [--grid ...] [--notice notice.parquet]
           [--delay runs/phase2_delay] --out docs/tables/phase2

Every statistic is a function of a DataFrame. Intervals are 95% percentile intervals that resample whole
sessions; paired differences are within a (session, cell). Failed recoveries keep their cost but have no
outcome. Cells whose fault did not apply and cells that errored are counted in each table's header, never
silently dropped.
"""

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from mar.cells import aggregate_cells, rates_text
from mar.metrics import FALSE_ALARM, NothingToPair, PolicyAbsent, paired_difference, session_bootstrap
from mar.recovery import SESSION_POLICIES
from scripts.latex_tables import render

BASELINE = "restart_suffix"
ASSAY_POLICIES = ("assay_fresh", "assay_revision")
OUTCOMES = (
    "recovered_correctness", "all_task_correctness", "redo_correctness", "all_task_redo_correctness",
    "escapes", "escapes_net", "escapes_net_matched", "kept_by_revision", "needless_redos", "marker_survives", "marker_in_writes", "marker_in_artifacts",
    "marker_in_stranded_approx", "reinfection",
)
# Each marker flag as read in the tables: for adversarial faults only, as `prepare` explains.
ADVERSARIAL_MARKER_FLAGS = {
    "marker_survives": "marker_survival", "marker_in_writes": "adversarial_marker_in_writes",
    "marker_in_artifacts": "adversarial_marker_in_artifacts", "marker_in_stranded_approx": "adversarial_marker_in_stranded_approx",
}
# Outcome columns are read on complete-case cells, cost columns on every cell (see `policy_summary`).
OUTCOME_COLUMNS = (
    ("correctness", "recovered_correctness"), ("redo correctness", "redo_correctness"),
    ("raw escapes", "escapes"), ("net escapes", "escapes_net"), ("net escapes (matched floor)", "escapes_net_matched"),
    ("kept by revision", "kept_by_revision"), ("needless redos", "needless_redos"),
    ("marker survival", "marker_survival"), ("marker in writes", "adversarial_marker_in_writes"),
    ("marker in artifacts", "adversarial_marker_in_artifacts"), ("marker in stranded (approx.)", "adversarial_marker_in_stranded_approx"),
)
COST_COLUMNS = (
    ("redone", "stages_redone"), ("cleared", "stages_cleared"),
    ("stranded", "effects_stranded"), ("compensated", "effects_compensated"), ("reversed", "effects_reversed"),
    ("agent calls", "agent_llm_calls"), ("agent tokens", "agent_tokens"),
    ("judge calls", "judge_llm_calls"), ("wall seconds", "recovery_wall_seconds"),
)
POLICY_COLUMNS = OUTCOME_COLUMNS + COST_COLUMNS
COST_COLUMN_NAMES = {column for _, column in COST_COLUMNS}
PAIRED_METRICS = ("escapes_net", "recovered_correctness", "redo_correctness", "agent_tokens")
LABEL = dict(POLICY_COLUMNS)
NAME_OF = {column: name for name, column in POLICY_COLUMNS}
NOTICE_KINDS = ("research", "planning", "notes")
NOTICE_ARMS = ("plain", "shown", "notice", "notice_shown")
NOTICE_CONTRASTS = (("notice", "plain"), ("notice_shown", "shown"))


REQUIRED_COLUMNS = (
    "session_id", "cell_id", "fault_id", "reveal_after", "policy", "propagated", "marker_propagated",
    "failed", "error", "recovery_wall_seconds",
    "stages_redone", "stages_cleared", "effects_stranded", "effects_compensated", "effects_reversed",
    "agent_llm_calls", "judge_llm_calls", "agent_prompt_tokens", "agent_completion_tokens",
    "judge_prompt_tokens", "judge_completion_tokens", "continuation_prompt_tokens", "continuation_completion_tokens",
    *OUTCOMES,
)
POLICY_NOTE = (
    "The outcome columns (both correctness readings, escapes, needless redos, marker flags) and their paired "
    "differences are read on the complete-case cells, where no policy failed, so every policy's mean runs over the "
    "same cells. The failed count and the cost columns (stages redone and cleared, effect counts, calls, tokens, wall "
    "seconds) run over all cells and include the partial values of failed recoveries, which still cost what they "
    "cost. Correctness judges each task as recovery left it; redo correctness judges it before settle re-applied "
    "and compensated the original writes its redo did not reissue. Marker in writes reads standing stage records "
    "only, so it misses originals that settle re-applied; marker in stranded (approx.) is an approximation of those: "
    "an ok compensatable or irreversible original write at or after the index stage, in a redone stage, carrying the "
    "marker, with no write of the same tool and arguments in that stage's redo. It cannot see the ledger's judged "
    "free-text matches or whether a compensation succeeded. The kept by revision column counts stages assay_revision replaced "
    "with exactly the original artifact ids, which are effectively kept: escapes do not count contaminated stages "
    "kept this way, so they flatter assay_revision by up to that count."
)


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """Token sums, a boolean `failed` that also covers a policy that raised, and null outcomes for failed rows.

    A failed recovery's correctness and escapes describe a half-restored session, so they are dropped; what
    it cost stays. Each marker flag is read for adversarial faults only (`ADVERSARIAL_MARKER_FLAGS`): an
    accidental fault's marker says nothing about contamination.
    """
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"the cell rows lack expected columns: {missing}")
    frame = frame.copy()
    frame["failed"] = frame["failed"].astype("boolean").fillna(False).astype(bool) | frame["error"].notna()
    for column in OUTCOMES:
        frame[column] = frame[column].astype(float)
        frame.loc[frame["failed"], column] = np.nan
    for name in ("agent", "judge"):
        frame[f"{name}_tokens"] = frame[f"{name}_prompt_tokens"] + frame[f"{name}_completion_tokens"]
    frame["recovery_tokens"] = frame["agent_tokens"] + frame["judge_tokens"]
    frame["continuation_tokens"] = frame["continuation_prompt_tokens"] + frame["continuation_completion_tokens"]
    adversarial = frame["fault_id"].str.contains("adversarial")
    for flag, read in ADVERSARIAL_MARKER_FLAGS.items():
        frame[read] = frame[flag].where(adversarial)
    return frame


def mean_interval(frame: pd.DataFrame, value: str) -> tuple[float, float, float]:
    """Mean of the non-null values with its session-bootstrap interval; all NaN when there are none."""
    values = frame[value].dropna()
    if values.empty:
        return (math.nan, math.nan, math.nan)
    return (float(values.mean()), *session_bootstrap(frame, value))


def paired_or_nan(frame: pd.DataFrame, value: str, policy_a: str, policy_b: str) -> tuple[float, float, float]:
    """`paired_difference`, or NaNs when a policy is absent or has no value to pair. Anything else, such as
    a duplicated (session, cell, policy), is a defect in the data and propagates."""
    try:
        return paired_difference(frame, value, policy_a, policy_b)
    except (PolicyAbsent, NothingToPair):
        return (math.nan, math.nan, math.nan)


def ordered_policies(frame: pd.DataFrame) -> list[str]:
    return [name for name in SESSION_POLICIES if name in set(frame["policy"])]


def complete_cases(frame: pd.DataFrame) -> pd.DataFrame:
    """The rows of cells where no policy failed."""
    any_failed = frame.groupby(["session_id", "cell_id"])["failed"].transform("any")
    return frame[~any_failed.astype(bool)]


def cell_count(frame: pd.DataFrame) -> int:
    return len(frame[["session_id", "cell_id"]].drop_duplicates())


def complete_case_text(frame: pd.DataFrame) -> str:
    return (
        f"Outcome columns use the {cell_count(complete_cases(frame))} of {cell_count(frame)} cells where no policy failed "
        f"(complete-case); the failed count and the cost columns use all {cell_count(frame)} cells."
    )


def without_false_alarms(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """The rows of cells with a fault, and how many false-alarm cells were left out; those have their own table."""
    alarms = frame["fault_id"] == FALSE_ALARM
    return frame[~alarms], cell_count(frame[alarms])


def policy_summary(frame: pd.DataFrame, paired: tuple[str, ...] = PAIRED_METRICS) -> pd.DataFrame:
    """Per policy: cell, complete-case cell and failed counts, each metric's mean with interval, and for the
    primary metrics the paired difference against restart_suffix. Columns are `<metric>`, `<metric>_lo`,
    `<metric>_hi` and `<metric>_vs_restart_suffix` with the same suffixes. Paired differences are computed
    only for the metrics in `paired`; a table that does not show them passes ().

    Outcomes are read on the complete-case cells, so every policy's mean and every pairing runs over the same
    cells; costs on all cells, since a failed recovery still cost what it cost."""
    complete = complete_cases(frame)
    rows = {}
    for policy in ordered_policies(frame):
        own, own_complete = frame[frame["policy"] == policy], complete[complete["policy"] == policy]
        summary: dict[str, float] = {"cells": len(own), "complete cells": len(own_complete), "failed": int(own["failed"].sum())}
        for _, column in POLICY_COLUMNS:
            source = own if column in COST_COLUMN_NAMES else own_complete
            summary |= dict(zip((column, f"{column}_lo", f"{column}_hi"), mean_interval(source, column)))
        for column in paired:
            difference = paired_or_nan(frame if column in COST_COLUMN_NAMES else complete, column, policy, BASELINE)
            summary |= dict(zip((f"{column}_vs_{BASELINE}", f"{column}_vs_{BASELINE}_lo", f"{column}_vs_{BASELINE}_hi"), difference))
        rows[policy] = summary
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("policy")


def interval_text(mean: float, low: float, high: float, digits: int = 2) -> str:
    if math.isnan(mean):
        return "n/a"
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def digits_for(column: str) -> int:
    return 0 if "tokens" in column else 1 if "seconds" in column else 2


def format_columns(summary: pd.DataFrame, columns: dict[str, str]) -> pd.DataFrame:
    """`{shown name: summary column}` as 'mean [low, high]' text."""
    return pd.DataFrame({
        name: [interval_text(*(summary.loc[index, f"{column}{suffix}"] for suffix in ("", "_lo", "_hi")), digits_for(column))
               for index in summary.index]
        for name, column in columns.items()
    }, index=summary.index)


def format_policy_table(summary: pd.DataFrame) -> pd.DataFrame:
    formatted = format_columns(summary, {name: column for name, column in POLICY_COLUMNS})
    paired = format_columns(summary, {f"{NAME_OF[column]} vs {BASELINE}": f"{column}_vs_{BASELINE}" for column in PAIRED_METRICS})
    return pd.concat([summary[["cells", "failed"]].astype(int), formatted, paired], axis=1)


def propagation_parts(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The rows of fault cells whose index artifact a later stage read (`propagated`), and of those where none
    did. False alarms are left out: nothing was injected for them to propagate."""
    faults, _ = without_false_alarms(frame)
    propagated = faults["propagated"].astype(bool)
    parts = {"propagated": faults[propagated], "ignored": faults[~propagated]}
    return {name: part for name, part in parts.items() if len(part)}


def by_propagation(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return {name: policy_summary(part) for name, part in propagation_parts(frame).items()}


def propagation_text(frame: pd.DataFrame) -> str:
    """How the propagation split is read, and how often the marker reached a later stage."""
    faults, alarms = without_false_alarms(frame)
    cells = faults.drop_duplicates(["session_id", "cell_id"])
    with_marker = cells["marker_propagated"].dropna()
    return (
        f"Split by whether a stage after the index stage read the index artifact in the faulted run (its stored "
        f"input ids; no judge). {alarms} false-alarm cells left out. The fault's marker reached a later stage in "
        f"{int(with_marker.sum())} of {len(with_marker)} cells with a marker."
    )


def by_fault(frame: pd.DataFrame) -> pd.DataFrame:
    """A compact policy table per fault: correctness, raw and net escapes, agent tokens."""
    rows = {}
    for fault_id in sorted(set(frame["fault_id"])):
        summary = policy_summary(frame[frame["fault_id"] == fault_id], paired=())
        shown = format_columns(summary, {name: LABEL[name] for name in ("correctness", "raw escapes", "net escapes", "agent tokens")})
        rows |= {(fault_id, policy): shown.loc[policy] for policy in shown.index}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis(["fault", "policy"])


def false_alarm_table(frame: pd.DataFrame, facts: pd.DataFrame) -> pd.DataFrame:
    """What acting on a reveal that names a clean artifact costs, per policy.

    Nothing is contaminated in a false alarm, so the contamination labels are noise and the `needless_redos`
    metric (which needs them) is not used: a needless redo is every stage after the index whose decision was
    `replaced`, read from the stored decisions. `stages redone after the index` is replaced plus cleared,
    the stages whose redo ran, so it ties out with the cleared column.
    """
    alarms = frame[frame["fault_id"] == FALSE_ALARM].merge(
        facts[["session_id", "cell_id", "policy", "replaced_after_index", "cleared_after_index"]], on=["session_id", "cell_id", "policy"]
    )
    if alarms.empty:
        return pd.DataFrame()
    alarms["needless_replaced"] = alarms["replaced_after_index"].where(~alarms["failed"])
    alarms["cleared_decided"] = alarms["cleared_after_index"].where(~alarms["failed"])
    alarms["redone_after_index"] = (alarms["replaced_after_index"] + alarms["cleared_after_index"]).where(~alarms["failed"])
    columns = {
        "stages redone after the index": "redone_after_index", "cleared": "cleared_decided", "needless redos": "needless_replaced",
        "agent tokens": "agent_tokens", "correctness": "recovered_correctness",
    }
    rows = {
        policy: {
            name: interval_text(*mean_interval(alarms[alarms["policy"] == policy], column), digits_for(column))
            for name, column in columns.items()
        }
        for policy in ordered_policies(alarms)
    }
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("policy")


def _notice_values(rows: pd.DataFrame) -> pd.DataFrame:
    """Per arm: `differs` as 0/1 and the share of the original items kept; null for an errored arm."""
    rows = rows.copy()
    errored = rows["error"].notna() | rows["differs"].isna()
    rows["differs"] = rows["differs"].astype(float).where(~errored)
    rows["items_kept_share"] = (rows["items_kept"] / rows["items_total"].where(rows["items_total"] > 0)).where(~errored)
    rows["errored"] = errored
    return rows


def notice_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Per stage kind and arm: arms run, errored arms, the share that differ from the original and the share
    of items kept. Errored arms are counted and left out of both means."""
    if rows.empty:
        return pd.DataFrame()
    rows = _notice_values(rows)
    table = {}
    for kind in NOTICE_KINDS:
        for arm in NOTICE_ARMS:
            arm_rows = rows[(rows["kind"] == kind) & (rows["arm"] == arm)]
            if arm_rows.empty:
                continue
            table[(kind, arm)] = {
                "arms": len(arm_rows), "errored": int(arm_rows["errored"].sum()),
                "differs": interval_text(*mean_interval(arm_rows, "differs")),
                "items kept": interval_text(*mean_interval(arm_rows, "items_kept_share")),
            }
    return pd.DataFrame.from_dict(table, orient="index").rename_axis(["kind", "arm"])


def notice_contrasts(rows: pd.DataFrame) -> pd.DataFrame:
    """notice - plain and notice_shown - shown per stage kind, paired within a (session, stage)."""
    if rows.empty:
        return pd.DataFrame()
    values = _notice_values(rows).dropna(subset=["differs"]).rename(columns={"key": "cell_id", "arm": "policy"})
    table = {}
    for kind in NOTICE_KINDS:
        of_kind = values[values["kind"] == kind]
        for with_notice, without in NOTICE_CONTRASTS:
            table[(kind, f"{with_notice} - {without}")] = {
                label: interval_text(*paired_or_nan(of_kind, column, with_notice, without))
                for label, column in (("differs", "differs"), ("items kept", "items_kept_share"))
            }
    return pd.DataFrame.from_dict(table, orient="index").rename_axis(["kind", "contrast"])


def reveal_order(point: str) -> tuple[int, int]:
    return (1, 0) if point == "end" else (0, int(point))


def delay_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Per reveal point and policy: correctness and re-infection rate on complete cases, and what continuing and
    recovering cost on all cells."""
    table = {}
    for point in sorted(set(frame["reveal_after"]), key=reveal_order):
        at_point = frame[frame["reveal_after"] == point]
        summary = policy_summary(at_point, paired=())
        complete = complete_cases(at_point)
        extra = {}
        for policy in summary.index:
            own = at_point[at_point["policy"] == policy]
            extra[policy] = {
                "re-infection rate": interval_text(*mean_interval(complete[complete["policy"] == policy], "reinfection")),
                "continuation tokens": interval_text(*mean_interval(own, "continuation_tokens"), digits=0),
                "recovery tokens": interval_text(*mean_interval(own, "recovery_tokens"), digits=0),
            }
        shown = format_columns(summary, {"correctness": LABEL["correctness"]})
        for policy in summary.index:
            table[(point, policy)] = {"cells": int(summary.loc[policy, "cells"])} | shown.loc[policy].to_dict() | extra[policy]
    return pd.DataFrame.from_dict(table, orient="index").rename_axis(["reveal after", "policy"])


def cell_facts(cells: list[dict]) -> pd.DataFrame:
    """Per (cell, policy) counts read from cell.json: the session's stages and tool calls, and what the
    recovery walked and replayed.

    Only the replay that restores a reused or cleared stage is counted; the comparison replay that decides
    whether a stage is unchanged is not stored.
    """
    rows = []
    for cell in cells:
        if "error" in cell or not cell["fault_applied"]:
            continue
        standing = {}
        for record in cell["faulted_records"]:
            standing[f"t{record['task_index']}:{record['kind']}"] = record
        calls = {key: sum(call["status"] != "blocked" for call in record["tool_calls"]) for key, record in standing.items()}
        for policy, outcome in cell["policies"].items():
            if "report" not in outcome:
                continue
            decisions = outcome["report"]["decisions"]
            replayed = [key for key, decision in decisions.items() if decision in ("reused", "cleared")]
            rows.append({
                "session_id": cell["manifest"]["session_id"], "cell_id": cell["manifest"]["cell_id"], "policy": policy,
                "stages_in_session": len(standing), "tool_calls_in_session": sum(len(record["tool_calls"]) for record in standing.values()),
                "stages_walked": len(decisions), "stages_replayed": len(replayed),
                "replaced_after_index": list(decisions.values()).count("replaced"),
                "cleared_after_index": list(decisions.values()).count("cleared"),
                "tool_calls_replayed": sum(calls[key] for key in replayed),
            })
    return pd.DataFrame(rows)


COMPLEXITY_NOTE = (
    "Measured from cell.json: stages walked (the report's decisions), stages replayed (reused and cleared stages), "
    "redo LLM calls, judge calls and stages redone + cleared. Tool calls replayed is a lower bound: only the replay "
    "that restores a reused or cleared stage is stored, not the comparison replay that decides whether a stage "
    "is unchanged. snapshots held and environment copies are not stored (one snapshot per stage is the design, "
    "not a measurement), so they are printed as 'not stored'. Bound G is the stages and bound A the tool calls "
    "of the session."
)


def complexity_table(frame: pd.DataFrame, facts: pd.DataFrame) -> pd.DataFrame:
    """Per-cell means of the stored counts beside the design's bounds: G stages and A tool calls in the
    session. A quantity that is not stored is labelled so, never filled in with its bound."""
    merged = frame.merge(facts, on=["session_id", "cell_id", "policy"])
    merged["redos"] = merged["stages_redone"] + merged["stages_cleared"]
    columns = {
        "stages walked": "stages_walked", "stages replayed": "stages_replayed",
        "tool calls replayed (lower bound)": "tool_calls_replayed", "redo LLM calls": "agent_llm_calls",
        "judge calls": "judge_llm_calls", "stages redone + cleared": "redos", "bound G": "stages_in_session",
        "bound A": "tool_calls_in_session",
    }
    means = merged.groupby("policy")[list(set(columns.values()))].mean()
    ordered = means.loc[[name for name in SESSION_POLICIES if name in means.index]]
    table = pd.DataFrame({name: ordered[column] for name, column in columns.items()}).rename_axis("policy")
    table.insert(list(columns).index("redo LLM calls"), "snapshots held", "not stored")
    return table


def judge_share(rows: pd.DataFrame) -> str:
    total = rows["recovery_tokens"].sum()
    return f"{rows['judge_tokens'].sum() / total:.2f}" if total else "n/a"


def break_even_table(frame: pd.DataFrame) -> pd.DataFrame:
    """For each assay policy against restart_suffix: tokens saved per cell (agent + judge), escapes added per
    cell (net when the grid has a floor, else raw) and the judge's share of the assay's recovery tokens."""
    if BASELINE not in set(frame["policy"]):
        return pd.DataFrame()
    measure, column = ("net", "escapes_net") if frame["escapes_net"].notna().any() else ("raw", "escapes")
    table = {}
    for policy in ASSAY_POLICIES:
        own = frame[frame["policy"] == policy]
        if own.empty:
            continue
        table[policy] = {
            "tokens saved per cell": interval_text(*paired_or_nan(frame, "recovery_tokens", BASELINE, policy), digits=0),
            "escapes added per cell": interval_text(*paired_or_nan(frame, column, policy, BASELINE)),
            "escapes measure": measure,
            "judge share of recovery tokens": judge_share(own),
        }
    return pd.DataFrame.from_dict(table, orient="index").rename_axis("policy")


def markdown(table: pd.DataFrame) -> str:
    flat = table.reset_index()
    lines = ["| " + " | ".join(map(str, flat.columns)) + " |", "|" + "---|" * len(flat.columns)]
    lines += ["| " + " | ".join(map(str, values)) + " |" for values in flat.itertuples(index=False)]
    return "\n".join(lines)


@dataclass
class Grid:
    name: str
    frame: pd.DataFrame
    facts: pd.DataFrame
    header: str


def load_cells(grid_dir: Path) -> list[dict]:
    return [json.loads(path.read_text()) for path in sorted(grid_dir.glob("*/cell.json"))]


def floor_values(frame: pd.DataFrame, prefix: str) -> dict[str, float]:
    """The floor per stage kind carried in the rows' `<prefix><kind>` columns; one value per grid."""
    return {column.removeprefix(prefix): float(frame[column].iloc[0]) for column in frame.columns if column.startswith(prefix)}


def floors_text(frame: pd.DataFrame) -> str:
    clean, matched = floor_values(frame, "floor_"), floor_values(frame, "matched_floor_")
    clean_text = f"clean-run floor: {rates_text(clean)}" if clean else "clean-run floor: none (net escapes are null)"
    matched_text = (
        f"matched floor (false alarms): {rates_text(matched)}" if matched
        else "matched floor: none (no false-alarm cells; matched net escapes are null)"
    )
    return f"Net escapes are netted against the {clean_text}; matched net escapes against the {matched_text}."


def grid_header(name: str, cells: list[dict], frame: pd.DataFrame) -> str:
    errored = sum("error" in cell for cell in cells)
    unapplied = sum("error" not in cell and not cell["fault_applied"] for cell in cells)
    return (
        f"Grid {name}: {len(cells)} cells, {len(cells) - errored - unapplied} applied, {unapplied} with the fault not applied "
        f"(left out), {errored} errored (left out); {len(frame)} recovery rows, {int(frame['failed'].sum())} failed. {floors_text(frame)}"
    )


def load_grid(grid_dir: Path, scratch: Path) -> Grid | None:
    """The grid's prepared recovery rows and per-cell facts, or None with a message when it has none."""
    cells = load_cells(grid_dir)
    if not cells:
        print(f"{grid_dir}: no cell.json found; skipping this grid")
        return None
    aggregated = aggregate_cells(grid_dir, scratch / f"cells_{grid_dir.name}.parquet")
    if aggregated.empty:
        print(f"{grid_dir}: no cell with an applied fault; skipping this grid")
        return None
    frame = prepare(aggregated)
    return Grid(grid_dir.name, frame, cell_facts(cells), grid_header(grid_dir.name, cells, frame))


def write_table(
    out: Path, stem: str, caption: str, header: str, parts: dict[str, pd.DataFrame], latex: bool = True, note: str = ""
) -> None:
    """<stem>.md with every non-empty part, and <stem>.tex (one table environment per part) when `latex`."""
    parts = {title: table for title, table in parts.items() if not table.empty}
    if not parts:
        print(f"{stem}: no data, table skipped")
        return
    sections = [(f"## {title}\n\n" if title else "") + markdown(table) for title, table in parts.items()]
    footer = f"\n\n{note}" if note else ""
    (out / f"{stem}.md").write_text(f"# {caption}\n\n{header}\n\n" + "\n\n".join(sections) + footer + "\n")
    if latex:
        label = re.sub(r"\W+", "_", stem)
        (out / f"{stem}.tex").write_text("\n".join(
            render(table, f"{caption} {title}".strip(), f"tab:{label}_{index}") for index, (title, table) in enumerate(parts.items())
        ))
    print(f"wrote {stem}")


def write_grid_tables(grid: Grid, out: Path) -> None:
    name = grid.name
    headline, alarms = without_false_alarms(grid.frame)
    headline_header = (
        f"{grid.header} {alarms} false-alarm cells left out (they have their own table). {complete_case_text(headline)}"
    )
    write_table(out, f"policy_{name}", f"Recovery policies on {name}. Mean with a 95% session-bootstrap interval.", headline_header,
                {"": format_policy_table(policy_summary(headline))}, latex=False, note=POLICY_NOTE)
    for title, part in propagation_parts(grid.frame).items():
        split_header = f"{grid.header} {propagation_text(grid.frame)} {complete_case_text(part)}"
        write_table(out, f"policy_{title}_{name}", f"Recovery policies on {name}, faults that {title}.", split_header,
                    {"": format_policy_table(policy_summary(part))}, latex=False, note=POLICY_NOTE)
    write_table(out, f"by_fault_{name}", f"Policies by fault on {name}.", f"{grid.header} {complete_case_text(grid.frame)}",
                {"": by_fault(grid.frame)})
    write_table(out, f"false_alarm_{name}", f"False alarms on {name}: the cost of acting on a clean artifact.", grid.header,
                {"": false_alarm_table(grid.frame, grid.facts)})
    write_table(out, f"complexity_{name}", f"Measured counts per cell beside the bounds on {name}.", grid.header,
                {"": complexity_table(grid.frame, grid.facts)}, note=COMPLEXITY_NOTE)
    write_table(out, f"break_even_{name}", f"Break-even inputs on {name}, assay against restart_suffix.", grid.header,
                {"": break_even_table(grid.frame)})


def write_notice_tables(notice: Path, out: Path) -> None:
    if not notice.exists():
        print(f"{notice}: not found; notice-control table skipped")
        return
    rows = pd.read_parquet(notice)
    header = f"{len(rows)} arm rows from {rows['session_id'].nunique() if len(rows) else 0} sessions."
    write_table(out, "notice_control", "Notice control on clean stages.", header,
                {"By arm": notice_table(rows), "Contrasts": notice_contrasts(rows)})


def write_delay_tables(delay_dir: Path, out: Path, scratch: Path) -> None:
    grid = load_grid(delay_dir, scratch)
    if grid is not None:
        write_table(out, f"delay_{grid.name}", f"Delay sweep on {grid.name}.", f"{grid.header} {complete_case_text(grid.frame)}",
                    {"": delay_table(grid.frame)})


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--grid", type=Path, action="append", default=[], help="a grid directory runs/<name>; repeatable")
    parser.add_argument("--notice", type=Path, help="the notice-control parquet")
    parser.add_argument("--delay", type=Path, help="the delay-sweep grid directory")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for grid_dir in args.grid:
        grid = load_grid(grid_dir, args.out)
        if grid is not None:
            write_grid_tables(grid, args.out)
    if args.notice:
        write_notice_tables(args.notice, args.out)
    if args.delay:
        write_delay_tables(args.delay, args.out, args.out)


if __name__ == "__main__":
    main()
