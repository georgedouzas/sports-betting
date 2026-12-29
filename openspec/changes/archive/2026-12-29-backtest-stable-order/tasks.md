# Tasks

Each group ends green on `pdm run formatting`, `pdm run checks`, `pdm run docs build` and `pdm run tests`, read from
the nox session summary line.

## 1. Stable order

- [x] 1.1 Add the scenario as a test in `tests/evaluation/test_backtest.py`, on data with many tied dates, and
  verify it fails first.
- [x] 1.2 Sort with `kind='stable'` in `backtest`.
- [x] 1.3 Run the full gate and record the result.
