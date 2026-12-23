# Proposal

## Why

Every backtest stakes the same fixed amount on every bet, so it shows how often a model finds value but not how a
bankroll would fare under a real staking plan. Kelly and proportional staking size each bet from the edge or from the
current cash. They can grow a bankroll faster than fixed stakes or ruin it, and a user should be able to see which
before betting. A user with their own plan should be able to test it the same way.

## What Changes

- A staking strategy is an object a user passes as the bettor's `stake`, in the way `classifier` takes an estimator.
  `stake` still accepts a number, which keeps meaning a fixed stake per bet.
- New public strategies in `sportsbet.evaluation`: `BaseStaking`, which a user subclasses to write their own,
  `FixedStaking`, `ProportionalStaking` and `KellyStaking`. They expose their parameters the scikit-learn way, so
  `BettorGridSearchCV` can tune them, as in `{'stake__fraction': [0.25, 0.5]}`.
- **BREAKING** After fit, a bettor exposes its strategy as `staking_`, and `stake_` is removed. A number given as
  `stake` becomes `FixedStaking(amount=stake)`.
- The backtest runs a bankroll through each test split, day by day. The strategy sizes each day's bets from the cash at
  the start of that day, and the day's stakes never exceed that cash.
- The backtest results keep the current unit-stake columns, which measure the model alone. They gain staked columns,
  which measure the model with its strategy: `Total staked`, `Yield percentage`, `Max drawdown percentage`, `Sharpe
  ratio` and `Sharpe ratio (unit stakes)`. `ROI percentage` and `Final cash` come from the staked bankroll.
- The backtest results are validated against a declared schema before they are returned, which they never were.
- `score`, which the grid search uses by default, becomes the Sharpe ratio of the staked daily profit, so a search can
  tune the strategy. With a fixed stake, the score equals today's.
- `build_bettor` puts the three strategies in scope, so the MCP `backtest` and `fit` tools reach them through `model`,
  as in `OddsComparisonBettor(stake=KellyStaking(fraction=0.5))`. A user's own strategy comes in through a bettor
  named as `models.py:BETTOR`.

## Non-goals

- Staking the value bets of upcoming fixtures. `bet` stays a boolean grid, and placing bets is the caller's job. A
  caller can call the fitted strategy themselves.
- Any change to how a bettor picks value bets.
- Commission, minimum stakes or stake rounding at a bookmaker.

## Capabilities

### New Capabilities

- `evaluation/staking`: what a staking strategy is, the three it ships, how a user writes their own, and how a strategy
  sizes a day's bets from the cash.

### Modified Capabilities

- `evaluation/bettors`: `stake` accepts a strategy, `staking_` replaces `stake_`, and `build_bettor` has the strategies
  in scope.
- `evaluation/backtesting`: the backtest runs a bankroll through each split, the results gain the staked columns,
  `score` uses the staked profit, and the grid search exposes the best bettor's `staking_`.

## Impact

- Ordering: this change is applied after `remove-execution` and `remove-cli`, so it touches no command line code, and
  its breaking change lands in the same release as theirs.
- Code: `evaluation/_base.py` gains the strategies and the bankroll walk, since a base module imports no sibling. It
  also changes the check of `stake`, `bet` and `score`. `evaluation/_model_selection.py` (`backtest`, its results
  schema and the grid search), `evaluation/_factory.py` and `evaluation/__init__.py` change.
- Tests: new cases in `tests/evaluation/test_base.py` and `test_model_selection.py`, including a regression test
  showing that a fixed stake reproduces today's backtest numbers.
- Docs: a staking section in `docs/overview/user_guide/bettor.md` with a runnable example on the sample data, and
  doctests on each strategy.
- Dependencies: none new.
