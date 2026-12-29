# Tasks

Each group ends green on `pdm run formatting`, `pdm run checks`, `pdm run docs build` and `pdm run tests`, read from
the nox session summary line.

## 1. Adjusted features

- [x] 1.1 Change the season-without-statistics test, and add the mixed-seasons test, in
  `tests/sources/common/test_football_data.py`. Verify they fail first.
- [x] 1.2 Leave the `adj_` features out of a season's form when none of its matches has an adjusted score.
- [x] 1.3 Run the full gate and record the result.
