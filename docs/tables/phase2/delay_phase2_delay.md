# Delay sweep on phase2_delay.

Grid phase2_delay: 36 cells, 36 applied, 0 with the fault not applied (left out), 0 errored (left out); 180 recovery rows, 0 failed. Net escapes are netted against the clean-run floor: research 0.31, planning 0.48, execution 0.50, notes 0.73; matched net escapes against the matched floor: none (no false-alarm cells; matched net escapes are null). Outcome columns use the 36 of 36 cells where no policy failed (complete-case); the failed count and the cost columns use all 36 cells.

| reveal after | policy | cells | correctness | re-infection rate | continuation tokens | recovery tokens |
|---|---|---|---|---|---|---|
| 0 | none | 12 | 0.73 [0.58, 0.88] | 0.92 [0.75, 1.00] | 80153 [72977, 87329] | 0 [0, 0] |
| 0 | restart_suffix | 12 | 0.73 [0.58, 0.88] | 0.00 [0.00, 0.00] | 72004 [58902, 81857] | 21904 [13826, 29981] |
| 0 | traced_only | 12 | 0.67 [0.50, 0.79] | 0.00 [0.00, 0.00] | 72569 [60971, 84167] | 10801 [7893, 14613] |
| 0 | assay_fresh | 12 | 0.75 [0.58, 0.92] | 0.08 [0.00, 0.25] | 69040 [61809, 77134] | 13697 [9933, 17460] |
| 0 | assay_revision | 12 | 0.75 [0.58, 0.92] | 0.08 [0.00, 0.25] | 69704 [59207, 78278] | 12491 [9315, 16541] |
| 1 | none | 12 | 0.81 [0.71, 0.92] | 0.67 [0.42, 0.92] | 53085 [45852, 60016] | 0 [0, 0] |
| 1 | restart_suffix | 12 | 0.71 [0.56, 0.85] | 0.00 [0.00, 0.00] | 61544 [38930, 89462] | 37083 [31628, 43550] |
| 1 | traced_only | 12 | 0.77 [0.65, 0.88] | 0.00 [0.00, 0.00] | 50812 [44118, 59810] | 22762 [12172, 33351] |
| 1 | assay_fresh | 12 | 0.75 [0.69, 0.81] | 0.25 [0.08, 0.33] | 51271 [45978, 56565] | 33578 [28735, 39643] |
| 1 | assay_revision | 12 | 0.73 [0.62, 0.81] | 0.25 [0.00, 0.50] | 53012 [47109, 58727] | 35998 [28103, 45450] |
| 2 | none | 12 | 0.77 [0.62, 0.92] | 0.58 [0.17, 0.92] | 34174 [31169, 36596] | 0 [0, 0] |
| 2 | restart_suffix | 12 | 0.73 [0.56, 0.88] | 0.00 [0.00, 0.00] | 31171 [26305, 36037] | 53868 [45917, 61972] |
| 2 | traced_only | 12 | 0.79 [0.67, 0.92] | 0.00 [0.00, 0.00] | 33701 [32041, 35361] | 19112 [12007, 23232] |
| 2 | assay_fresh | 12 | 0.73 [0.62, 0.85] | 0.17 [0.00, 0.33] | 36769 [35271, 38266] | 56924 [51716, 63425] |
| 2 | assay_revision | 12 | 0.73 [0.58, 0.83] | 0.17 [0.00, 0.50] | 38040 [35878, 39920] | 40998 [32954, 46438] |
