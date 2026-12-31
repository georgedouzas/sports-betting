# Design

## Context

`_backtest_split` calls `bettor._run_bankroll(X_test, Y_test, O_test)`, which computes the probabilities, the latest
odds and the value bets in `_predict_value_bets` and returns only the stakes, the unit returns, the placed bets and the
cash. The probabilities are the normalized win probabilities of the selected markets, the ones the value bets come
from. `Y` holds settled values, 1 won, 0 lost, 0.5 void, and 0.25 or 0.75 for the halves of a quarter line.
`compute_implied_probabilities` removes the margin of a complementary group in proportion. `BACKTEST_RESULTS_SCHEMA`
is strict and lists every column.

## Goals / Non-Goals

**Goals:**

- Measure the probabilities of any bettor, beside the bets they lead to.
- Give the market's own probabilities as the baseline on the same outcomes.

**Non-Goals:**

- A calibration curve or reliability table as an output. The backtest returns one row per split. A caller who wants the
  curve fits the bettor and calls `predict_proba`.
- Forecast metrics in `score`. The Sharpe ratio stays the default score, and a caller who wants log loss in a search
  passes `scoring`, which `BettorGridSearchCV` already supports.
- The refund probabilities a bettor predicts. They describe a push, and a push is not a plain outcome.

## Decisions

### Score only the plain outcomes

A void or half-settled bet is neither won nor lost, and log loss and the Brier score are defined on a binary outcome.
Counting a half win as 0.75 would score a probability of a win against a value that is not one. The plain outcomes are
the large majority on every market but quarter lines, so leaving the rest out loses little.

### The odds are scored on the same outcomes as the model

An outcome counts only where the model's probability and the latest odds are both present, so the two log losses are
comparable. The odds' probabilities are those of the odds the bettor bets at, the latest column of each market, made
margin-free across its group by `compute_implied_probabilities`, with the columns renamed from the odds columns to the
markets they price.

### `_run_bankroll` returns the probabilities and the odds

The backtest needs the probabilities and the odds of the test split, which `_run_bankroll` already computes, so it
returns them beside what it returns now, as a private named tuple, rather than the backtest predicting a second time.
The change `closing-line-value` needs the odds too, and whichever lands second extends the first.

### Round to four decimals, and missing rather than zero

A log loss near 0.6 differs from the market's by the third decimal, so one decimal would hide the comparison. Zero is a
perfect score, so a split without a plain outcome reports missing values, and the schema marks the five columns
nullable.

### Ten equal-width bins

Ten bins is the common choice, and a fixed number keeps the backtest's signature unchanged. It lives in a constant,
`CALIBRATION_BINS`, beside the schema.

## Risks / Trade-offs

- [The columns change the results of every backtest] → They are added after the existing columns and before the
  per-market ones, and a caller reading columns by name is unaffected. The docs' column list changes with them.
- [An `OddsComparisonBettor` scores close to its odds] → It derives its probabilities from the odds, which is what the
  comparison should show.
