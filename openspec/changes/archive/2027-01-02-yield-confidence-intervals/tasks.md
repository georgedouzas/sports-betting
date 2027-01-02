# Tasks

## 1. Backtest

- [x] 1.1 Write the failing tests in `tests/evaluation/test_backtest.py` for "Resampling parameters", "Yield confidence
  intervals", "Bootstrap over betting days" and "Reproducible resampling". Verify they fail.
- [x] 1.2 In `src/sportsbet/evaluation/_backtest.py`, check the three keywords, draw one seed per split, resample the
  test dates of each split, compute the four bounds, and declare them as optional columns of
  `BACKTEST_RESULTS_SCHEMA`. Document the keywords. Verify the tests of 1.1 and the existing backtest tests pass.

## 2. MCP server

- [x] 2.1 Write the failing test in `tests/mcp/test_server.py` for "Resampling a backtest". The parity test already
  fails for the new keywords. Verify they fail.
- [x] 2.2 Add `n_resamples`, `confidence_level` and `random_state` to the `backtest` tool in
  `src/sportsbet/mcp/_server.py`. Verify the MCP tests pass.

## 3. Documentation

- [x] 3.1 In the Backtesting section of `docs/overview/user_guide/bettor.md`, describe the intervals and what they
  cover, with an example that backtests with `n_resamples=1000`. Verify with
  `env -u ODDS_API_KEY DISABLE_MKDOCS_2_WARNING=true pdm run properdocs build --strict`.

## 4. Gate

- [x] 4.1 Run the full gate in order: formatting twice, `pdm run checks`, the strict docs build, then
  `env -u ODDS_API_KEY pdm run tests`, reading each verdict from the nox session summary lines on 3.12, 3.13 and 3.14.
