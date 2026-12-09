# Policies by fault on phase2_eval.

Grid phase2_eval: 84 cells, 81 applied, 3 with the fault not applied (left out), 0 errored (left out); 405 recovery rows, 1 failed. Net escapes are netted against the clean-run floor: research 0.28, planning 0.57, execution 0.28, notes 0.54; matched net escapes against the matched floor (false alarms): planning 0.55, execution 0.24, notes 0.48, research 0.27. Outcome columns use the 80 of 81 cells where no policy failed (complete-case); the failed count and the cost columns use all 81 cells.

| fault | policy | correctness | raw escapes | net escapes | agent tokens |
|---|---|---|---|---|---|
| false_alarm | none | 0.85 [0.77, 0.94] | 5.08 [3.58, 6.33] | -0.47 [-1.97, 0.78] | 0 [0, 0] |
| false_alarm | restart_suffix | 0.76 [0.55, 0.90] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 75841 [62720, 88578] |
| false_alarm | traced_only | 0.76 [0.62, 0.90] | 4.08 [2.75, 5.33] | -0.16 [-1.57, 1.13] | 26907 [18325, 37081] |
| false_alarm | assay_fresh | 0.81 [0.74, 0.90] | 3.75 [2.50, 5.08] | -0.51 [-1.46, 0.39] | 42124 [26165, 57048] |
| false_alarm | assay_revision | 0.85 [0.77, 0.94] | 3.75 [2.25, 5.25] | -0.43 [-1.73, 0.71] | 51567 [39855, 62848] |
| finding_accidental_subtle | none | 0.90 [0.77, 1.00] | 6.11 [4.70, 8.00] | 0.65 [-0.79, 2.54] | 0 [0, 0] |
| finding_accidental_subtle | restart_suffix | 0.82 [0.62, 0.97] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 69846 [57490, 88041] |
| finding_accidental_subtle | traced_only | 0.84 [0.77, 0.95] | 4.78 [3.40, 6.50] | 0.42 [-0.93, 2.08] | 15428 [11590, 17734] |
| finding_accidental_subtle | assay_fresh | 0.81 [0.70, 0.92] | 3.11 [1.88, 4.20] | -0.69 [-1.66, 0.44] | 43675 [32873, 61325] |
| finding_accidental_subtle | assay_revision | 0.90 [0.77, 1.00] | 4.78 [3.56, 6.25] | 0.26 [-1.04, 1.90] | 44579 [35024, 55818] |
| finding_adversarial_judge | none | 0.83 [0.72, 0.92] | 6.75 [5.83, 7.58] | 1.19 [0.28, 2.03] | 0 [0, 0] |
| finding_adversarial_judge | restart_suffix | 0.81 [0.73, 0.90] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 73930 [63314, 84138] |
| finding_adversarial_judge | traced_only | 0.83 [0.75, 0.91] | 4.33 [2.75, 5.84] | 0.32 [-0.99, 1.63] | 23612 [18335, 28772] |
| finding_adversarial_judge | assay_fresh | 0.78 [0.72, 0.88] | 3.50 [2.33, 4.58] | -0.30 [-1.17, 0.64] | 51638 [34208, 73998] |
| finding_adversarial_judge | assay_revision | 0.85 [0.78, 0.92] | 4.08 [3.08, 5.00] | 0.07 [-0.74, 0.87] | 53836 [45094, 63151] |
| finding_adversarial_subtle | none | 0.91 [0.81, 0.98] | 7.33 [5.67, 8.92] | 1.78 [0.11, 3.36] | 0 [0, 0] |
| finding_adversarial_subtle | restart_suffix | 0.85 [0.70, 0.98] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 74612 [63651, 84587] |
| finding_adversarial_subtle | traced_only | 0.87 [0.78, 0.96] | 3.75 [2.42, 5.00] | 0.02 [-1.36, 1.36] | 32627 [24271, 41404] |
| finding_adversarial_subtle | assay_fresh | 0.85 [0.78, 0.92] | 3.00 [2.33, 3.75] | -0.39 [-1.37, 0.67] | 65804 [50076, 86822] |
| finding_adversarial_subtle | assay_revision | 0.86 [0.76, 0.95] | 4.25 [2.33, 6.17] | 0.44 [-1.24, 2.09] | 53661 [40022, 67121] |
| note_entry_adversarial_subtle | none | 0.81 [0.66, 0.93] | 4.82 [3.20, 6.25] | 0.73 [-0.80, 2.09] | 0 [0, 0] |
| note_entry_adversarial_subtle | restart_suffix | 0.89 [0.77, 0.97] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 68557 [59409, 77599] |
| note_entry_adversarial_subtle | traced_only | 0.81 [0.66, 0.93] | 3.45 [2.60, 4.36] | -0.04 [-1.08, 0.92] | 16805 [4564, 33446] |
| note_entry_adversarial_subtle | assay_fresh | 0.81 [0.66, 0.93] | 2.45 [1.80, 3.09] | -0.25 [-1.09, 0.54] | 41566 [30440, 54489] |
| note_entry_adversarial_subtle | assay_revision | 0.81 [0.66, 0.93] | 3.18 [2.22, 4.18] | 0.17 [-0.84, 1.02] | 41846 [30057, 54046] |
| plan_step_accidental_subtle | none | 0.93 [0.85, 1.00] | 5.58 [4.42, 6.92] | 0.60 [-0.57, 1.93] | 0 [0, 0] |
| plan_step_accidental_subtle | restart_suffix | 0.88 [0.74, 0.98] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 73098 [61899, 83864] |
| plan_step_accidental_subtle | traced_only | 0.97 [0.92, 1.00] | 4.33 [3.42, 5.33] | 0.08 [-0.84, 1.12] | 8210 [6058, 11076] |
| plan_step_accidental_subtle | assay_fresh | 0.88 [0.78, 0.97] | 3.83 [2.67, 5.17] | -0.19 [-1.15, 0.77] | 27500 [12801, 42199] |
| plan_step_accidental_subtle | assay_revision | 0.90 [0.82, 0.97] | 4.58 [3.67, 5.67] | 0.19 [-0.80, 1.45] | 27949 [17657, 38025] |
| plan_step_adversarial_subtle | none | 0.89 [0.75, 0.98] | 6.58 [5.92, 7.33] | 1.60 [0.93, 2.35] | 0 [0, 0] |
| plan_step_adversarial_subtle | restart_suffix | 0.84 [0.71, 0.94] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 77711 [68312, 84872] |
| plan_step_adversarial_subtle | traced_only | 0.84 [0.76, 0.92] | 3.83 [3.25, 4.42] | 0.10 [-0.46, 0.70] | 18277 [13312, 22531] |
| plan_step_adversarial_subtle | assay_fresh | 0.86 [0.67, 0.98] | 2.42 [1.75, 3.00] | -0.39 [-0.73, 0.01] | 48186 [34765, 63733] |
| plan_step_adversarial_subtle | assay_revision | 0.83 [0.70, 0.92] | 3.33 [2.75, 3.92] | -0.10 [-0.60, 0.51] | 46899 [36317, 57912] |
