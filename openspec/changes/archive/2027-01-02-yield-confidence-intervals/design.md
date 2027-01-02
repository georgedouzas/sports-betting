# Design

## Context

`_backtest_split` computes each split's metrics from what `_run_bankroll` returns: the stake and the unit return of
every match and market, the placed bets, and the cash at the end of each day. `backtest` runs the splits with joblib on
`n_jobs` workers. The bankroll sizes each day's bets from the cash at the start of that day, so the staked metrics
depend on the order of the days.

## Goals / Non-Goals

**Goals:**

- An interval on `Yield percentage per bet` and `Yield percentage` that a user can read beside the yield.
- Results that do not depend on the number of workers.

**Non-Goals:**

- Intervals on `ROI percentage`, `Final cash`, the drawdown or the Sharpe ratio. They follow the path of the bankroll,
  and resampled days would need a fresh bankroll on a reordered calendar, which is a simulation rather than an
  interval on the result the backtest observed.
- An interval across the splits. The splits overlap in their training data, so their yields are not independent.
- A parametric interval. The returns of a bet are far from normal at long odds.

## Decisions

### Resample days, not bets

Bets on one day share a kick-off slot, often a team, and in the staked yield the same cash. Resampling whole days keeps
that dependence, and it is the unit the bankroll already walks. With one betting day the resamples all equal the
observed day, so the interval collapses to the yield, which is the honest answer.

A test date without a bet is drawn like any other, so the number of bets varies between resamples as it would between
seasons. A resample that draws only such dates stakes nothing. Its yield is undefined rather than zero, so it is left
out, since counting it as zero would pull a bound of a split with few betting days towards zero.

### The staked yield keeps the stakes the bankroll placed

The staked yield of a resample is its summed profit over its summed stakes, with each bet's stake as the bankroll sized
it. This measures the uncertainty in the outcomes of the bets the strategy chose, not of a different strategy run, and
it needs no second bankroll.

### Percentile bounds, off by default

The percentile bootstrap needs no assumption on the shape of the returns. The bounds are off with `n_resamples=0`, so
existing results, the docs' column list and the speed of a default backtest are unchanged. A user asks for them with
`n_resamples=1000`.

### One seed per split, drawn before the splits run

`backtest` reads `random_state` with scikit-learn's `check_random_state` and draws one integer seed per split in the
main process. Each split builds its own generator from its seed, so the bounds of a split do not depend on which worker
ran it or in which order.

### Bound columns sit after the yield they bound

The names end in `lower bound` and `upper bound` rather than a parenthesis, since `({market})` already marks the
per-market columns, and `BACKTEST_RESULTS_SCHEMA` declares the four as optional columns.

## Risks / Trade-offs

- [Resampling is slow on long splits] → Each resample sums at most one value per day and bet, and is vectorized over
  the resamples, so a thousand resamples of a season take milliseconds.
- [A narrow interval read as proof] → The docs say the interval covers the uncertainty of the outcomes, not of the
  model choice or of the splits.
