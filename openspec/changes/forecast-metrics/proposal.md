# Proposal

## Why

Every metric a backtest reports today measures the bets, so a model whose probabilities are badly calibrated shows up
only as a poor yield, long after the cause could have been found (#199). Log loss, the Brier score and the
calibration error measure the probabilities themselves, on every match and market rather than on the few that became
bets, and the same numbers for the bookmaker's margin-free prices say whether the model knows more than the market.

## What Changes

- The backtest results gain five columns after `Sharpe ratio (unit stakes)`: `Log loss`, `Log loss of the odds`,
  `Brier score`, `Brier score of the odds` and `Calibration error`.
- They are computed on every match and selected market of the test split whose outcome is a plain win or loss. A void
  or half-settled outcome is left out, since it is neither.
- The model's metrics use the probabilities the bettor bets with. The odds metrics use the margin-free probabilities of
  the latest odds the bettor bets at, on the same matches and markets.
- `Calibration error` is the expected calibration error over ten equal-width bins of the model's probabilities.
- A split with no plain outcome has the five columns missing.
- The MCP `backtest` tool returns the new columns as it returns the others, with no new argument.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `evaluation/backtesting`: the results carry forecast metrics of the probabilities beside the betting metrics.

## Impact

- `src/sportsbet/evaluation/_backtest.py`, `src/sportsbet/evaluation/_bettor.py` (what `_run_bankroll` returns) and
  their tests.
- `docs/overview/user_guide/bettor.md`, whose Backtesting section lists the result columns.
- No new dependency. scikit-learn's `log_loss` and `brier_score_loss` are already available.
