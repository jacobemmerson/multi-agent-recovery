Labels for judging whether two artifacts or stage outputs differ.

- `../judge_sample_phase1.csv`: Phase 1 judge-agreement sample, 50 hand-labelled artifact pairs.
- `cleared_<grid>.csv` and `.key.csv`: 60 cleared stages per grid, exported blind by
  `mar cells sample-cleared` (texts in random order, the key beside).
- `model_graded_<grid>.csv` and `.reasons.csv`: the same rows labelled by Claude Haiku, with its reasons.
- `hand_<grid>.csv` and `.md`: 10 rows per grid labelled by hand; the `.md` is the same sheet for reading.

Score a sheet with `mar cells score-labels <sheet> --key cleared_<grid>.key.csv`.
