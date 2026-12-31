# Design

## Context

`backtest` fits the bettor on each training split and calls `_run_bankroll` on the test split, which returns the
stakes, the unit returns, the placed bets and the end-of-day cash. The bettor bets at the latest odds column of each
market in `O`, `{provider}__{market}__{event_status}__{n}min`, which is the bet moment. `O` holds prices only, and the
lines live in `X` as features.

No bundled source carries a price later than the bet moment. football-data prices every match at `preplay` 0, from
prices the feed records before the close, and reads its closing columns (`AvgCH`, `MaxCH`, `PSCH` and the rest) only
to fill an empty earlier column. The Odds API source prices the moments the statistics carry, and `preplay` 0 is its
only pre-match moment. `compute_implied_probabilities` in `core` already removes the margin within each complementary
group.

## Goals / Non-Goals

**Goals:**

- Report closing line value in the backtest, for any bettor and any source that can supply closing prices.
- Supply closing prices from football-data without changing what an existing extraction returns.
- Keep the MCP server in step with the Python API.

**Non-Goals:**

- Closing line value of line markets. `O` carries no line, so the library cannot tell whether a closing total of 2.5
  is the bet's total. A later change can add the lines to the closing data.
- Closing prices as a second provider or a later moment of the same extraction. Every provider's prices become
  features of `X` up to the bet moment, so a closing provider at `preplay` 0 would leak the close into the features.
- Closing line value in `score` or `BettorGridSearchCV`. The Sharpe ratio stays the default score.

## Decisions

### Closing prices come in a second frame, `closing_odds`

The caller extracts the closing prices with a second dataloader over the same statistics and selection, whose rows are
the same matches in the same order, since a row of `X` is a match with a snapshot at the target moment. `backtest`
checks that `closing_odds` has the index of `O`, sorts it with the same indices as `X`, `Y` and `O`, and slices it with
each split. The closing column of a market is the latest one, chosen as the bettor chooses its own, by
`_find_latest_odds_column`. Its provider may differ from `O`'s, so a caller can measure market-average bets against
the Pinnacle close in a source of their own.

An alternative was a moment later than the bet inside `O`. It breaks the rule that the bettor bets at the latest moment
of `O`, and it needs every source to name a closing moment.

### The value of a bet is against the margin-free close

A bet's value is `odds * p_close - 1`, where `p_close` is the closing probability of its market with the margin
removed in proportion across its complementary group, which is what `compute_implied_probabilities` gives. A bet whose
group lacks a closing price is not counted, and `Number of bets with closing price` says how many were. Against the raw
closing price a bettor would look worse than it is by the margin, which differs between bookmakers.

### `_run_bankroll` hands the backtest the odds it bet at

`_backtest_split` needs the odds of each placed bet. `_run_bankroll` already computes them in `_predict_value_bets`,
so it returns them beside what it returns now rather than the backtest selecting them a second time. The change to
`forecast-metrics` makes the same change for the probabilities, and whichever lands second extends the first.

### football-data reads its closing prices behind `closing=True`

`_normalize_feed_columns` drops the closing columns after back-filling. With `closing=True` it instead renames each
closing column over its earlier twin and leaves a missing closing price missing, so the snapshots keep their providers,
markets and moment. The flag is a constructor parameter stored unchanged, as Contract requires, and the statistics
source ignores it because only the odds source takes it.

### The MCP server reads closing odds from a second saved file

`backtest` takes `closing_dataloader`, a path saved by `extract_train_data`, and `extract_train_data` takes
`odds_closing`. `build_dataloader` refuses `odds_closing=True` for any odds source but football-data before it checks
for a key, so the message names the flag. The parity test maps `closing_odds` to `closing_dataloader` and `closing` to
`odds_closing`, as it maps `key_env` to `odds_key_env`.

## Risks / Trade-offs

- [The two extractions differ in rows] → `backtest` refuses `closing_odds` whose index is not that of `O`, naming the
  parameter.
- [football-data records closing prices only in recent seasons] → Earlier seasons have none, so their bets are not counted, and
  `Number of bets with closing price` shows it.
- [A bettor that bets at the close] → Its closing line value is zero by construction, which is correct and documented.
