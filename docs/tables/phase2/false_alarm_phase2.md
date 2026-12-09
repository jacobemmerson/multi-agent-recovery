# False alarms on phase2: the cost of acting on a clean artifact.

Grid phase2: 112 cells, 104 applied, 8 with the fault not applied (left out), 0 errored (left out); 520 recovery rows, 2 failed. Net escapes are netted against the clean-run floor: research 0.36, planning 0.51, execution 0.47, notes 0.73; matched net escapes against the matched floor (false alarms): planning 0.38, execution 0.50, notes 0.59, research 0.30.

| policy | stages redone after the index | cleared | needless redos | agent tokens | correctness |
|---|---|---|---|---|---|
| none | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 0 [0, 0] | 0.71 [0.57, 0.83] |
| restart_suffix | 13.00 [13.00, 13.00] | 0.00 [0.00, 0.00] | 13.00 [13.00, 13.00] | 86889 [76939, 96839] | 0.73 [0.59, 0.88] |
| traced_only | 2.56 [1.44, 3.69] | 0.00 [0.00, 0.00] | 2.56 [1.44, 3.69] | 21646 [12818, 30378] | 0.69 [0.56, 0.82] |
| assay_fresh | 6.44 [5.88, 7.12] | 3.50 [2.69, 4.38] | 2.94 [2.25, 3.62] | 53639 [49336, 58883] | 0.73 [0.61, 0.84] |
| assay_revision | 9.25 [8.62, 10.00] | 4.38 [3.88, 4.81] | 4.88 [4.00, 6.00] | 66518 [58378, 75707] | 0.76 [0.64, 0.89] |
