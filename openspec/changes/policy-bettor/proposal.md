# Proposal

## Why

A bettor today has to predict probabilities, and the library turns them into value bets and hands those to a staking
strategy. A policy trained with reinforcement learning does not work that way. Its action is the bet itself, which
matches to back and how much to stake, so it is a bettor and not a staking strategy, and the library has no place to
put it and no environment to train it in (#195).

## What Changes

- `BaseBettor` gains one step a subclass may override, the decision of one matchday: from that day's input data, its
  latest odds and the cash at its start, return which bets the bettor takes and the stake of each. The default keeps
  today's path, probabilities, then value bets, then `staking_`, so every existing bettor behaves as it does now.
- `bet`, `score` and `backtest` read the bets and the stakes from that step, so a bettor that overrides it is
  backtested, scored and asked for fixtures bets like any other.
- A new `PolicyBettor(policy, max_matches, betting_markets=None, init_cash=10000.0)` wraps a policy the caller trained.
  It takes no `stake`, since its policy sizes the bets. It predicts no probabilities, so `predict_proba` and `predict`
  raise `AttributeError` with a message that says so.
- A new `BettingEnv(X, Y, O, max_matches=None, betting_markets=None, init_cash=10000.0)` in
  `sportsbet.evaluation.environments` follows the Gymnasium `Env` interface over training data. One step is one
  matchday in date order, the observation holds the features, the latest odds, a mask of the real matches and the
  cash, the action is the fraction of the cash staked on each bet, and the reward is the log growth of the cash.
- `BettingEnv` and `PolicyBettor` build the observation and settle the stakes through one shared step, so a policy
  sees at bet time exactly what it saw in training.
- A new optional extra, `rl`, installs `gymnasium`. The default install and `sportsbet.evaluation` do not need it.

## Capabilities

### New Capabilities

- `evaluation/betting-environment`: the Gymnasium environment over training data, its spaces, its step, its reward
  and its end, and the observation it shares with `PolicyBettor`.

### Modified Capabilities

- `evaluation/bettors`: a bettor may decide the bets and stakes of a date itself, `PolicyBettor` is added, and a grid
  search bets as its best bettor.
- `evaluation/backtesting`: the bankroll, the staked metrics and the unit columns read the bets and the stakes a bettor
  decides, so a bettor that decides its own is backtested on the same terms.

## Impact

- Code: `src/sportsbet/evaluation/_bettor.py` (the matchday step and the bankroll walk), a new
  `src/sportsbet/evaluation/_policy.py` (the shared observation and settlement and `PolicyBettor`), a new subpackage
  `src/sportsbet/evaluation/environments/` with `_betting.py` (`BettingEnv`), and
  `src/sportsbet/evaluation/__init__.py`.
- Dependencies: `gymnasium` behind the new `rl` extra, and in the `tests` and `docs` development groups.
- Documentation: a "Reinforcement learning" section in `docs/overview/user_guide/bettor.md`, with an example that
  trains nothing heavier than a fixed policy, so the build needs no learning library.
- MCP: no tool changes. A `PolicyBettor` written in a file reaches `backtest`, `fit` and `bet` through the
  `models.py:BETTOR` reference `build_bettor` already accepts. Training a policy in the environment is a loop the
  caller runs, so the environment has no tool.
- Nothing breaks for an existing bettor, staking strategy or backtest.
