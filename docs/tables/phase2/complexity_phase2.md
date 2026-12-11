# Measured counts per cell beside the bounds on phase2.

Grid phase2: 112 cells, 104 applied, 8 with the fault not applied (left out), 0 errored (left out); 520 recovery rows, 2 failed. Net escapes are netted against the clean-run floor: research 0.36, planning 0.51, execution 0.47, notes 0.73; matched net escapes against the matched floor (false alarms): planning 0.38, execution 0.50, notes 0.59, research 0.30.

| policy | stages walked | stages replayed | tool calls replayed (lower bound) | snapshots held | redo LLM calls | judge calls | stages redone + cleared | bound G | bound A |
|---|---|---|---|---|---|---|---|---|---|
| none | 0.0 | 0.0 | 0.0 | not stored | 0.0 | 0.0 | 0.0 | 16.0 | 20.58653846153846 |
| restart_suffix | 14.0 | 0.0 | 0.0 | not stored | 35.91346153846154 | 1.2211538461538463 | 14.0 | 16.0 | 20.58653846153846 |
| traced_only | 13.23076923076923 | 8.990384615384615 | 10.471153846153847 | not stored | 10.846153846153847 | 0.2403846153846154 | 4.240384615384615 | 16.0 | 20.58653846153846 |
| assay_fresh | 13.23076923076923 | 7.480769230769231 | 8.788461538461538 | not stored | 22.923076923076923 | 8.096153846153847 | 8.39423076923077 | 16.0 | 20.58653846153846 |
| assay_revision | 13.192307692307692 | 7.1923076923076925 | 7.134615384615385 | not stored | 21.567307692307693 | 2.8365384615384617 | 9.25 | 16.0 | 20.58653846153846 |

Measured from cell.json: stages walked (the report's decisions), stages replayed (reused and cleared stages), redo LLM calls, judge calls and stages redone + cleared. Tool calls replayed is a lower bound: only the replay that restores a reused or cleared stage is stored, not the comparison replay that decides whether a stage is unchanged. snapshots held and environment copies are not stored (one snapshot per stage is the design, not a measurement), so they are printed as 'not stored'. Bound G is the stages and bound A the tool calls of the session.
