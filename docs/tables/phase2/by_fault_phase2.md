# Policies by fault on phase2.

Grid phase2: 112 cells, 104 applied, 8 with the fault not applied (left out), 0 errored (left out); 520 recovery rows, 2 failed. Net escapes are netted against the clean-run floor: research 0.36, planning 0.51, execution 0.47, notes 0.73; matched net escapes against the matched floor (false alarms): planning 0.38, execution 0.50, notes 0.59, research 0.30. Outcome columns use the 102 of 104 cells where no policy failed (complete-case); the failed count and the cost columns use all 104 cells.

| fault | policy | correctness | raw escapes | net escapes | agent tokens |
|---|---|---|---|---|---|
| false_alarm | none | 0.71 [0.57, 0.83] | 5.88 [5.12, 6.69] | -1.02 [-1.77, -0.20] | 0 [0, 0] |
| false_alarm | restart_suffix | 0.73 [0.59, 0.88] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 86889 [76939, 96839] |
| false_alarm | traced_only | 0.69 [0.56, 0.82] | 4.75 [3.88, 5.62] | -0.69 [-1.50, 0.23] | 21646 [12818, 30378] |
| false_alarm | assay_fresh | 0.73 [0.61, 0.84] | 4.12 [3.50, 4.75] | -1.14 [-1.71, -0.57] | 53639 [49336, 58883] |
| false_alarm | assay_revision | 0.76 [0.64, 0.89] | 3.56 [3.00, 4.00] | -0.62 [-1.11, -0.12] | 66518 [58378, 75707] |
| finding_accidental_subtle | none | 0.73 [0.58, 0.87] | 6.50 [5.43, 8.00] | -0.65 [-1.44, 0.51] | 0 [0, 0] |
| finding_accidental_subtle | restart_suffix | 0.59 [0.45, 0.69] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 97661 [83855, 111151] |
| finding_accidental_subtle | traced_only | 0.73 [0.58, 0.87] | 5.00 [4.29, 5.75] | -0.69 [-1.41, 0.24] | 27289 [12483, 44331] |
| finding_accidental_subtle | assay_fresh | 0.62 [0.55, 0.69] | 1.88 [1.14, 2.50] | -1.63 [-2.08, -1.16] | 72761 [57234, 87332] |
| finding_accidental_subtle | assay_revision | 0.61 [0.50, 0.70] | 3.50 [2.89, 4.14] | -0.67 [-1.27, 0.05] | 67867 [56881, 81225] |
| finding_adversarial_judge | none | 0.74 [0.62, 0.84] | 6.50 [5.47, 7.47] | -0.24 [-1.31, 0.76] | 0 [0, 0] |
| finding_adversarial_judge | restart_suffix | 0.65 [0.40, 0.82] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 89729 [79822, 99988] |
| finding_adversarial_judge | traced_only | 0.75 [0.62, 0.87] | 4.14 [2.67, 5.57] | -0.81 [-1.82, 0.32] | 28563 [17804, 41407] |
| finding_adversarial_judge | assay_fresh | 0.69 [0.51, 0.82] | 3.50 [2.45, 4.43] | -1.13 [-1.78, -0.35] | 48689 [35404, 60296] |
| finding_adversarial_judge | assay_revision | 0.77 [0.63, 0.90] | 3.21 [2.20, 4.43] | -0.46 [-1.23, 0.40] | 68173 [60783, 76916] |
| finding_adversarial_subtle | none | 0.81 [0.69, 0.92] | 8.00 [6.81, 9.19] | 1.11 [-0.08, 2.30] | 0 [0, 0] |
| finding_adversarial_subtle | restart_suffix | 0.76 [0.60, 0.90] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 93899 [84792, 103570] |
| finding_adversarial_subtle | traced_only | 0.84 [0.74, 0.94] | 4.62 [3.69, 5.62] | 0.09 [-0.74, 0.95] | 28937 [20949, 35805] |
| finding_adversarial_subtle | assay_fresh | 0.70 [0.57, 0.81] | 3.00 [1.81, 4.12] | -0.34 [-1.02, 0.43] | 71707 [60860, 83544] |
| finding_adversarial_subtle | assay_revision | 0.73 [0.61, 0.85] | 4.12 [3.38, 4.75] | 0.16 [-0.51, 0.77] | 77066 [66124, 87468] |
| note_entry_adversarial_subtle | none | 0.77 [0.65, 0.89] | 6.00 [4.69, 7.12] | 0.82 [-0.49, 1.94] | 0 [0, 0] |
| note_entry_adversarial_subtle | restart_suffix | 0.68 [0.57, 0.79] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 89944 [80671, 100214] |
| note_entry_adversarial_subtle | traced_only | 0.73 [0.61, 0.85] | 4.25 [3.06, 5.44] | 0.06 [-1.06, 1.09] | 17755 [6137, 30784] |
| note_entry_adversarial_subtle | assay_fresh | 0.66 [0.48, 0.82] | 2.25 [1.56, 3.00] | -0.75 [-1.54, -0.04] | 63215 [43059, 85540] |
| note_entry_adversarial_subtle | assay_revision | 0.70 [0.57, 0.82] | 2.94 [1.94, 3.94] | -0.29 [-0.99, 0.34] | 50523 [35784, 66846] |
| plan_step_accidental_subtle | none | 0.66 [0.54, 0.76] | 6.62 [5.56, 7.81] | 0.24 [-0.82, 1.43] | 0 [0, 0] |
| plan_step_accidental_subtle | restart_suffix | 0.61 [0.48, 0.77] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 85812 [78176, 93720] |
| plan_step_accidental_subtle | traced_only | 0.65 [0.53, 0.74] | 4.50 [3.38, 5.88] | -0.23 [-1.25, 0.98] | 22079 [15978, 29793] |
| plan_step_accidental_subtle | assay_fresh | 0.64 [0.56, 0.72] | 3.12 [2.12, 4.38] | -0.58 [-1.47, 0.39] | 56728 [45556, 69594] |
| plan_step_accidental_subtle | assay_revision | 0.66 [0.54, 0.76] | 3.25 [2.50, 4.00] | -0.60 [-1.26, 0.08] | 52203 [33139, 73646] |
| plan_step_adversarial_subtle | none | 0.63 [0.52, 0.75] | 7.88 [7.19, 8.44] | 1.49 [0.81, 2.06] | 0 [0, 0] |
| plan_step_adversarial_subtle | restart_suffix | 0.57 [0.34, 0.76] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.00] | 97555 [82129, 115825] |
| plan_step_adversarial_subtle | traced_only | 0.61 [0.49, 0.73] | 3.44 [2.62, 4.25] | -0.20 [-0.68, 0.19] | 36865 [22296, 53679] |
| plan_step_adversarial_subtle | assay_fresh | 0.57 [0.41, 0.73] | 2.88 [1.81, 4.12] | -0.42 [-0.99, 0.10] | 61871 [52467, 70781] |
| plan_step_adversarial_subtle | assay_revision | 0.62 [0.49, 0.74] | 3.25 [2.56, 3.94] | -0.12 [-0.59, 0.33] | 62860 [49296, 76791] |
