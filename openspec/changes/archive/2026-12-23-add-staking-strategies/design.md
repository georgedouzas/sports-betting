# Design

## Context

See proposal.md, Why, for the motivation, and the three spec deltas for the requirements. The state that shapes the
approach:

- `BaseBettor.__init__` stores `stake`, and `_check` turns it into the float `stake_` at fit. `backtest` sizes nothing:
  `_fit_bet` in `_model_selection.py` multiplies the summed unit returns of a split by `stake_` once
  (`_model_selection.py:63`).
- `score` in `_base.py` sums the unit returns of the value bets per date and takes their annualised Sharpe ratio.
  `BettorGridSearchCV` scores with it by default.
- `bet` computes the normalised probabilities and the latest odds column of each market, then keeps at most one value
  bet per complementary group. A strategy needs those same probabilities and odds.
- `evaluation/_base.py` is a base module, so the Structure rule forbids it to import a sibling. It is 576 lines and
  imports only `core`.
- The backtest results frame is a public boundary, and nothing validates it against a schema today.
- `build_bettor` evaluates a model expression in a namespace that `_factory.py` fills. That is how the MCP tools reach
  a model, so a name added there reaches the MCP server with no tool change.

## Goals / Non-Goals

**Goals:**

- A fixed stake gives today's numbers where the cash never runs out, so existing users see only new columns.
- A user's strategy is an ordinary scikit-learn estimator. It clones, pickles with the bettor, prints its parameters,
  and is searchable.
- One bankroll walk serves both `backtest` and `score`, so the two cannot disagree.

**Non-Goals:**

- Staking the fixtures. `bet` is unchanged.
- Partial days. Every bet on one date shares the cash at the start of that date, whatever the kickoff times.

## Decisions

### D1. The strategy is the bettor's `stake`

The user chose the bettor over a `backtest(..., staking=...)` argument, so a grid search can tune the strategy and a
saved bettor carries it. It goes in the existing `stake` parameter rather than a new one. "How much to stake" is one
concept, and two parameters would need a rule for which wins. `stake` keeps accepting a number, so no existing call
changes.

### D2. Strategies are scikit-learn estimators, cloned at fit

`BaseStaking` subclasses `BaseEstimator` and declares `compute_stakes` abstract. That gives `get_params`, `set_params`,
`clone` and a readable `repr` for free, and makes `{'stake__fraction': [...]}` work in `BettorGridSearchCV`, since
scikit-learn already searches nested estimator parameters. The Contract rule keeps `stake` unmodified, so `_check`
stores `clone(stake)`, or `FixedStaking(amount=stake)` for a number, as `staking_`. It then checks the strategy's
parameters with `check_scalar`, so a bad `fraction` fails at fit with the same message shape a bad `init_cash` does.

- Alternative considered: a plain callable. A callable has no parameters a search can see and no `repr` worth
  printing, and it does not clone.

### D3. The strategies and the bankroll walk live in `_base.py`

`_check` must build `FixedStaking`, and `score` must run the bankroll walk, and both are in the base module. The
Structure rule says a base module imports no sibling and absorbs what it needs by merging. So `BaseStaking`, the three
strategies and a private `_run_bankroll` go into `_base.py`. They follow its order: the private functions first, then
the public ones, then the classes. `_model_selection.py` already imports from `_base`, so `backtest` reaches the walk
there. The tests follow the source tree into `tests/evaluation/test_base.py`.

- Alternative considered: a new `_staking.py`. `_base.py` would then import a sibling, which the Structure rule
  forbids.

### D4. One call per date, with arrays in and an array out

`compute_stakes(probabilities, odds, value_bets, cash)` takes NumPy arrays for one date's matches and returns their
stakes. Calling it per date rather than per bet lets a strategy see every bet competing for the same cash, which
simultaneous Kelly needs. Arrays rather than frames keep the contract small and fast, since the walk calls it once per
test date. `_run_bankroll` checks every result: the shape, that it is finite and not negative, and that it is zero off
the value bets. It raises `ValueError` naming the strategy, since a strategy's output crosses into the library from
user code. It then scales the date's stakes down to the cash and adds the profit.

### D5. A shared private step behind `bet`

`bet` and the walk need the same normalised probabilities, the latest odds and the value-bet mask. A private
`_predict_value_bets(X, O)` returns all three, and `bet` returns its mask. That way the strategy sees exactly the
probabilities that chose the bets, and `bet`'s behaviour does not change.

### D6. `staking_` replaces `stake_`

A derived attribute holds one kind of thing. Keeping `stake_` as a float for a number and `None` for a strategy would
make every reader branch. `BettorGridSearchCV.fit` copies `staking_` where it copied `stake_`. This is the change's
one breaking point. It lands in the same release as `remove-execution` and `remove-cli`.

### D7. Two Sharpe ratios, with the staked one as `score`

The user asked for both. `score` uses the staked daily profit, so the default grid search ranks strategies. The
backtest also reports `Sharpe ratio (unit stakes)`, the same formula on unit returns, which measures the model alone.
The Sharpe ratio does not change when every stake is scaled by the same amount, so with a fixed stake the staked score
equals today's unit score, and existing searches pick the same candidates.

### D8. A schema for the backtest results

The Schema rule requires a public frame to be validated. The results frame has never had a schema, and this change
adds columns to it. So `_model_selection.py` declares a `pandera` schema for it, with the index levels, each column's
type, the non-negative counts and stakes, and a check that `Max drawdown percentage` lies between 0 and 100. `backtest`
validates against it before returning. The per-market columns are matched with a regex column.

### D9. Proving the fixed stake changes nothing

Before any code changes, the current `backtest` and `score` outputs for `OddsComparisonBettor(alpha=0.03)` on the
England sample with `TimeSeriesSplit(2)` are recorded into the test as literals. The regression test then compares the
new output's unit columns, `ROI percentage`, `Final cash` and `score` with them.

## Risks / Trade-offs

- [The day-by-day walk is slower than today's single multiplication] → It runs once per test date with small arrays.
  The backtest test suite's run time is compared before and after, and a slowdown above about 20 percent is profiled
  before merge.
- [Kelly on poorly calibrated probabilities ruins the bankroll quickly] → That is what the backtest exists to show.
  `max_fraction` defaults to `0.1`, and the docs state the risk once, plainly.
- [A user's strategy returns a frame rather than an array] → The walk converts the result with `np.asarray` before
  checking it, so a frame of the right shape works and anything else fails with the shape message.
- [`_base.py` grows by a few hundred lines] → The Structure rule asks for this over a sibling import. If it grows
  further, splitting the base belongs in its own change.

## Migration Plan

1. Implement and archive `remove-execution` and `remove-cli`.
2. Record the regression literals (D9).
3. Land the strategies, the walk, the metrics, the schema and the docs in one `feat!:` commit, with a
   `BREAKING CHANGE` footer naming `stake_` and its replacement `staking_`.

Rollback is a revert of that commit.
