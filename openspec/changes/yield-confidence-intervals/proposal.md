# Proposal

## Why

A backtest gives one yield per split, and a yield of 4% on 150 bets at odds near 2 is well inside what luck produces,
yet nothing in the results says so (#200). A confidence interval on the yield tells a user whether a split's result
is evidence of an edge or noise, and it costs a few thousand sums over data the backtest already holds.

## What Changes

- `backtest` takes the keywords `n_resamples=0`, `confidence_level=0.95` and `random_state=None`.
- With `n_resamples` above zero, each split gains `Yield percentage per bet lower bound` and `upper bound` after
  `Yield percentage per bet`, and `Yield percentage lower bound` and `upper bound` after `Yield percentage`.
- The bounds are percentile bootstrap intervals over the betting days of the split, resampled with replacement, so the
  bets of one day stay together. The staked yield is resampled with the stakes the bankroll placed.
- `random_state` seeds the resampling, and the same seed gives the same bounds whatever `n_jobs` is.
- With `n_resamples=0`, the default, the results are unchanged.
- The MCP `backtest` tool takes the three keywords, as the parity test requires.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `evaluation/backtesting`: the backtest reports bootstrap confidence intervals on its two yields.
- `interfaces/mcp-server`: the `backtest` tool takes the resampling keywords.

## Impact

- `src/sportsbet/evaluation/_backtest.py`, `src/sportsbet/mcp/_server.py` and their tests.
- `docs/overview/user_guide/bettor.md` (Backtesting).
- No new dependency.
