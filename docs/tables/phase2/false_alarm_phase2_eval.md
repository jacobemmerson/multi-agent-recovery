# False alarms on phase2_eval: the cost of acting on a clean artifact.

Grid phase2_eval: 84 cells, 81 applied, 3 with the fault not applied (left out), 0 errored (left out); 405 recovery rows, 1 failed. Net escapes are netted against the clean-run floor: research 0.28, planning 0.57, execution 0.28, notes 0.54; matched net escapes against the matched floor (false alarms): planning 0.55, execution 0.24, notes 0.48, research 0.27.

| policy | stages redone after the index | cleared | needless redos | agent tokens | correctness |
|---|---|---|---|---|---|
| none | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0 [0, 0] | 0.85 [0.77, 0.94] |
| restart_suffix | 13.00 [13.00, 13.00] | 0.00 [0.00, 0.00] | 13.00 [13.00, 13.00] | 75841 [62720, 88578] | 0.76 [0.55, 0.90] |
| traced_only | 2.92 [1.92, 4.25] | 0.00 [0.00, 0.00] | 2.92 [1.92, 4.25] | 26907 [18325, 37081] | 0.76 [0.62, 0.90] |
| assay_fresh | 5.75 [3.92, 7.67] | 2.92 [2.58, 3.42] | 2.83 [1.33, 4.42] | 42124 [26165, 57048] | 0.81 [0.74, 0.90] |
| assay_revision | 6.92 [5.42, 8.67] | 3.92 [3.17, 4.58] | 3.00 [1.67, 4.58] | 51567 [39855, 62848] | 0.85 [0.77, 0.94] |
