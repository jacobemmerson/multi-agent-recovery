# Break-even inputs on phase2, assay against restart_suffix.

Grid phase2: 112 cells, 104 applied, 8 with the fault not applied (left out), 0 errored (left out); 520 recovery rows, 2 failed. Net escapes are netted against the clean-run floor: research 0.36, planning 0.51, execution 0.47, notes 0.73; matched net escapes against the matched floor (false alarms): planning 0.38, execution 0.50, notes 0.59, research 0.30.

| policy | tokens saved per cell | escapes added per cell | escapes measure | judge share of recovery tokens |
|---|---|---|---|---|
| assay_fresh | 15106 [9133, 20812] | -0.81 [-1.23, -0.41] | net | 0.21 |
| assay_revision | 24513 [20194, 29612] | -0.35 [-0.82, 0.06] | net | 0.06 |
