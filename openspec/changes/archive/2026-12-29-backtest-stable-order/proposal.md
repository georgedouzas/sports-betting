# Proposal

## Why

`backtest` sorts its rows with an unstable sort, so matches sharing a kick-off time change order even when `X` is
already in date order, and its folds are not the ones `TimeSeriesSplit` gives on `X` (#182). A user checking a fold
by hand, or comparing with `BettorGridSearchCV`, gets other bets and another final cash.

## What Changes

- `backtest` sorts with a stable sort, so rows in date order keep their order and its folds equal `cv.split(X)`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `evaluation/backtesting`: the sort keeps the order of rows sharing a date.

## Impact

- `src/sportsbet/evaluation/_backtest.py` and `tests/evaluation/test_backtest.py`.
- A backtest of data with tied dates can report other numbers than before, the ones its folds of `X` give.
