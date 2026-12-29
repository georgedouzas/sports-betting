# Tasks

Each group ends green on `pdm run formatting`, `pdm run checks`, `pdm run docs build` and `pdm run tests`, read from
the nox session summary line.

## 1. The message

- [x] 1.1 Change the unknown-market test in `tests/evaluation/test_bettor.py` to expect the absent name and the
  markets of `Y`, and verify it fails first.
- [x] 1.2 Name them in the error of `_select_markets`.
- [x] 1.3 Run the full gate and record the result.
