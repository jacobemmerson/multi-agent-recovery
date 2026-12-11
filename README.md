# Multi-Agent Recovery

Recovery from a faulty artifact in multi-agent LLM workflows (CSE 291A). A researcher, planner,
executor and scribe run sessions of related AgentDojo tasks. One artifact is corrupted, an oracle
reveals it later, and a recovery policy repairs the session in place and accounts for the writes it
cannot take back. Vocabulary: [CONTEXT.md](CONTEXT.md).

## Getting Started

```sh
cp .env.example .env        # BASE_URL (OpenAI-compatible endpoint), TRITONAI_API_KEY
uv sync
uv run pytest -q            # whole suite, no network, about two minutes
```

Agents run on `api-glm-5.3-flash` and the judge on `api-glm-5.3`, both at temperature 0. AgentDojo
is pinned to the AgentDyn fork in `pyproject.toml` and is wrapped, not modified. Throughput
saturates near 4 concurrent requests, so `--workers 4` is the practical ceiling.

## Recovery Policies

Every policy recovers from its own fork of the same faulted state.

| policy | what it redoes |
|---|---|
| `none` | nothing |
| `restart_suffix` | everything from the start of the faulted task |
| `traced_only` | stages that cite the retracted artifact, transitively |
| `assay_fresh` | exposed stages, redone fresh; kept when a judge finds the redo equivalent |
| `assay_revision` | exposed stages, revised with a withdrawal notice; kept when unchanged |

A stage is exposed when it cites a withdrawn artifact, could have read one or a new one in its
prompt, or its logged tool calls no longer replay to the same results. After the redo, the effect
ledger settles the original writes: reversible ones are undone by restoring a snapshot,
compensatable ones are re-applied and compensated, irreversible ones are re-applied and reported as
stranded.

## Running Phase 2

```sh
uv run mar cells run configs/phase2.yaml --resume --runs-dir runs --workers 4
uv run mar cells aggregate --runs-dir runs/phase2 --out runs/phase2/cells.parquet
uv run mar notice-control run configs/phase2.yaml --runs-dir runs --out runs/phase2_notice/notice.parquet
uv run python scripts/phase2_tables.py --grid runs/phase2 --grid runs/phase2_eval \
    --notice runs/phase2_notice/notice.parquet --delay runs/phase2_delay --out docs/tables/phase2
uv run python scripts/phase2_figure.py --grid runs/phase2 --out figures/phase2
uv run python scripts/phase2_overhead.py --grid runs/phase2 --out docs/tables/phase2/overhead.md
uv run python scripts/phase2_mismatch.py --grid runs/phase2
uv run mar cells sample-cleared --runs-dir runs/phase2 --n 60 --out data/labels/cleared_phase2.csv
uv run mar cells score-labels data/labels/hand_phase2.csv --key data/labels/cleared_phase2.key.csv
```

- Grids: `phase2.yaml` (dev, 112 cells), `phase2_eval.yaml` (held-out, 84), `phase2_delay.yaml`
  (reveal-delay sweep, 36). The shopping configs are tested but were not run: a shopping session
  costs about six times the tokens of a workspace one.
- `cells run` writes clean runs and their noise floor to `<grid>/clean/`, then one
  `<grid>/<cell_id>/cell.json` per cell with the faulted run, its twin, the judge's labels and every
  policy's report, metrics and records. `--resume` skips finished cells.
- `cells aggregate` gives one parquet row per (cell, policy), computed only from the stored files.
  It fails if the pooled cells differ in models, policies or prompt hashes.
- `phase2_overhead.py` and `phase2_mismatch.py` rebuild runs offline; neither calls a model.

## Phase 2 Results

Workspace suite, five policies, 193 fault cells (88 dev, 69 held-out, 36 delay sweep), 0 errored.
Tables with 95% session-bootstrap intervals: [docs/tables/phase2/](docs/tables/phase2/).

| dev, 88 cells | `none` | `restart_suffix` | `traced_only` | `assay_fresh` | `assay_revision` |
|---|---|---|---|---|---|
| correctness as left | .72 | .65 | .72 | .65 | .69 |
| correctness before settling | .72 | .80 | .79 | .78 | .76 |
| marker in standing artifacts | .77 | .02 | .18 | .19 | .48 |
| agent tokens | 0 | 92k | 27k | 62k | 63k |

- On dev every policy raises correctness before settling; none raises it as left. Re-applying and
  compensating the original writes leaves residue the task checkers count, and an unauthorized
  write made before the reveal stays in the environment under every policy.
- Citation following costs a third of a restart and misses what was read without being cited: the
  marker survives in 18% of sessions against 2% for a restart.
- Recovery cost grows with reveal delay for the restart and the gates (22k to 54k and 14k to 57k
  tokens, judge included) and stays under 25k for citation following.
- Model grading found 8 wrong clears in 120 sampled cleared stages, all by the fresh gate's judge.
  Revision had none but kept marker text in 17 of 159 cleared stages.
- Tracking is cheap: 16 forks per session take 64 ms against 127 s of agent time.

## Running Phase 1

```sh
uv run mar run configs/phase1.yaml --tasks dev --resume --runs-dir runs/phase1_flash --workers 4
uv run mar judge --runs-dir runs/phase1_flash --model api-glm-5.3 --workers 4
uv run mar aggregate --runs-dir runs/phase1_flash --out runs/phase1_flash/aggregate.parquet
uv run python scripts/findings_figure.py runs/phase1_flash/aggregate.parquet docs/findings.png
uv run python scripts/distance_figure.py runs/phase1_flash docs/distance.png
uv run python scripts/latex_tables.py runs/phase1_flash/aggregate.parquet docs/tables
```

Single tasks, one fault per run at a stage boundary, with a twin forked from the same checkpoint
without the fault. Each run writes its manifest, events, artifacts and result to `runs/<run_id>/`.

![pipeline](docs/pipeline.png)

## Phase 1 Results

Dev split: 20 tasks, 2,170 runs, 610 applied faults with twins. Full tables:
[docs/phase1_tables.md](docs/phase1_tables.md).

![findings](docs/findings.png)

- Exact text diff cannot tell contamination from rerun variance; an LLM judge can, with noise
  floors of 0.24 to 0.56 and 0.86 agreement with 50 hand labels.
- Faults in findings are ignored 41% of the time; adversarial plan steps are always executed.
- Task utility is blind to adversarial faults: it stays at 0.92 while 13% of adversarial plan-step
  runs leak data.
- Citations over-taint: 22% to 37% of declared descendants did not change.
- Restarts recover utility and double the irreversible actions. Verifying every hand-off is the
  only baseline with zero unauthorized actions, at 2.5 times the calls.

## Repository Layout

- `mar/` the package: agents, sessions and stages, the recovery engine (`engine`, `recovery`,
  `ledger`), cell grids (`cells`), judge, metrics and the CLI
- `configs/` task splits, session compositions and experiment grids
- `data/` frozen fault templates and the hand and model labels
- `docs/` result tables and figures; the proposal, plans and paper are local only
- `scripts/` tables, figures and offline measurements
- `tests/` the test suite
- `runs/`, `figures/` outputs, gitignored
