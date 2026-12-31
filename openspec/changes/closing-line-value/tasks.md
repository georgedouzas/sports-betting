# Tasks

## 1. Backtest

- [ ] 1.1 Write the failing tests in `tests/evaluation/test_backtest.py` for "Closing odds input" and "Closing line
  value": a non-DataFrame, a frame of other matches, the value of a bet that beat the close, a line market left out,
  and no columns without closing odds. Verify they fail.
- [ ] 1.2 In `src/sportsbet/evaluation/_bettor.py`, return the odds of each bet from `_run_bankroll` beside its current
  results, and update its callers. In `src/sportsbet/evaluation/_backtest.py`, take `closing_odds`, check it, sort and
  slice it with the splits, compute the two columns with `compute_implied_probabilities`, and declare them as optional
  columns of `BACKTEST_RESULTS_SCHEMA`. Document the keyword. Verify the tests of 1.1 and the existing backtest tests
  pass.

## 2. football-data closing prices

- [ ] 2.1 Write the failing tests for "Football-data closing prices" in `tests/sources/odds/test_football_data.py`,
  from recorded feed rows. Verify they fail.
- [ ] 2.2 Give `FootballDataOddsSource` the parameter `closing=False`, and read the closing columns over their earlier
  twins in `src/sportsbet/sources/_common/_football_data.py` when it is true. Verify the tests of 2.1 and the existing
  football-data tests pass.

## 3. MCP server

- [ ] 3.1 Write the failing tests in `tests/mcp/test_server.py` and `tests/mcp/test_builders.py`: a backtest with
  `closing_dataloader` returns `CLV percentage`, `odds_closing=True` with `odds_api` raises `BuildError`, and the parity
  test maps `closing_odds` and `closing`. Verify they fail.
- [ ] 3.2 Add `odds_closing` to `build_dataloader` and `extract_train_data`, and `closing_dataloader` to `backtest`, in
  `src/sportsbet/mcp/`. Verify the tests of 3.1 and the existing MCP tests pass.

## 4. Documentation

- [ ] 4.1 In the Backtesting section of `docs/overview/user_guide/bettor.md`, explain closing line value with an
  example that extracts football-data's closing prices and backtests against them. In
  `docs/overview/user_guide/sources.md`, describe `closing=True`. Verify with
  `env -u ODDS_API_KEY DISABLE_MKDOCS_2_WARNING=true pdm run properdocs build --strict`.

## 5. Gate

- [ ] 5.1 Run the full gate in order: formatting twice, `pdm run checks`, the strict docs build, then
  `env -u ODDS_API_KEY pdm run tests`, reading each verdict from the nox session summary lines on 3.12, 3.13 and 3.14.
