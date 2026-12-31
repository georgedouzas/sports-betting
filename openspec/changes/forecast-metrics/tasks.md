# Tasks

## 1. Forecast metrics

- [ ] 1.1 Write the failing tests in `tests/evaluation/test_backtest.py` for "Forecast metrics", "Plain outcomes" and
  "Calibration error", and the forecast columns of "Backtest results": a known Brier score, a split without a plain
  outcome, a push left out, a calibrated bin, and the column order. Verify they fail.
- [ ] 1.2 In `src/sportsbet/evaluation/_bettor.py`, return the probabilities and the odds from `_run_bankroll` in a
  private named tuple, and update `score` and the backtest to read it. Verify the existing bettor and backtest tests
  pass.
- [ ] 1.3 In `src/sportsbet/evaluation/_backtest.py`, compute the five columns on the plain outcomes, with
  `CALIBRATION_BINS = 10`, and add them to `BACKTEST_RESULTS_SCHEMA` as nullable columns. Document them in the
  `backtest` docstring. Verify the tests of 1.1 pass.

## 2. Documentation

- [ ] 2.1 In the Backtesting section of `docs/overview/user_guide/bettor.md`, describe the forecast columns and the
  comparison with the odds, and add them to the asserted column list. Verify with
  `env -u ODDS_API_KEY DISABLE_MKDOCS_2_WARNING=true pdm run properdocs build --strict`.

## 3. Gate

- [ ] 3.1 Run the full gate in order: formatting twice, `pdm run checks`, the strict docs build, then
  `env -u ODDS_API_KEY pdm run tests`, reading each verdict from the nox session summary lines on 3.12, 3.13 and 3.14.
