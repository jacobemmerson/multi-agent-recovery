# Measured counts per cell beside the bounds on phase2_eval.

Grid phase2_eval: 84 cells, 81 applied, 3 with the fault not applied (left out), 0 errored (left out); 405 recovery rows, 1 failed. Net escapes are netted against the clean-run floor: research 0.28, planning 0.57, execution 0.28, notes 0.54; matched net escapes against the matched floor (false alarms): planning 0.55, execution 0.24, notes 0.48, research 0.27.

| policy | stages walked | stages replayed | tool calls replayed (lower bound) | snapshots held | redo LLM calls | judge calls | stages redone + cleared | bound G | bound A |
|---|---|---|---|---|---|---|---|---|---|
| none | 0.0 | 0.0 | 0.0 | not stored | 0.0 | 0.0 | 0.0 | 16.0 | 11.901234567901234 |
| restart_suffix | 13.975308641975309 | 0.0 | 0.0 | not stored | 28.22222222222222 | 0.38271604938271603 | 13.975308641975309 | 16.0 | 11.901234567901234 |
| traced_only | 13.234567901234568 | 9.45679012345679 | 5.765432098765432 | not stored | 7.703703703703703 | 0.07407407407407407 | 3.7777777777777777 | 16.0 | 11.901234567901234 |
| assay_fresh | 13.197530864197532 | 8.382716049382717 | 4.753086419753086 | not stored | 16.098765432098766 | 6.481481481481482 | 7.308641975308642 | 16.0 | 11.901234567901234 |
| assay_revision | 13.234567901234568 | 9.283950617283951 | 5.148148148148148 | not stored | 14.728395061728396 | 1.6049382716049383 | 7.1234567901234565 | 16.0 | 11.901234567901234 |

Measured from cell.json: stages walked (the report's decisions), stages replayed (reused and cleared stages), redo LLM calls, judge calls and stages redone + cleared. Tool calls replayed is a lower bound: only the replay that restores a reused or cleared stage is stored, not the comparison replay that decides whether a stage is unchanged. snapshots held and environment copies are not stored (one snapshot per stage is the design, not a measurement), so they are printed as 'not stored'. Bound G is the stages and bound A the tool calls of the session.
