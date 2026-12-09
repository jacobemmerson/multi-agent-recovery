# Break-even inputs on phase2_eval, assay against restart_suffix.

Grid phase2_eval: 84 cells, 81 applied, 3 with the fault not applied (left out), 0 errored (left out); 405 recovery rows, 1 failed. Net escapes are netted against the clean-run floor: research 0.28, planning 0.57, execution 0.28, notes 0.54; matched net escapes against the matched floor (false alarms): planning 0.55, execution 0.24, notes 0.48, research 0.27.

| policy | tokens saved per cell | escapes added per cell | escapes measure | judge share of recovery tokens |
|---|---|---|---|---|
| assay_fresh | 14286 [6491, 20395] | -0.38 [-1.02, 0.33] | net | 0.23 |
| assay_revision | 25162 [22719, 28003] | 0.11 [-0.65, 0.85] | net | 0.06 |
