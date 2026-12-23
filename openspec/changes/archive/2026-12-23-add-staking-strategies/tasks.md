# Tasks

Start only once `remove-execution` and `remove-cli` are implemented and archived. The change ends green on
`pdm run formatting`, `pdm run checks`, `pdm run docs build` and `pdm run tests`, read from the nox session summary
lines, with `tests-3.12`, `tests-3.13` and `tests-3.14` among them and the docs build run with no secret set. Commits
follow the angular convention and carry no `Co-Authored-By` trailer. Group 1 to group 4 land as one commit (5.3).

## 1. Baseline

- [x] 1.1 Before changing any code, record `backtest(OddsComparisonBettor(alpha=0.03), X, Y, O,
  cv=TimeSeriesSplit(2), n_jobs=1)` and the fitted bettor's `score(X, Y, O)` on the England sample, and the run time of
  `pytest tests/evaluation` (design D9). Write the unit columns, `ROI percentage`, `Final cash` and the score into a
  regression test in `tests/evaluation/test_model_selection.py`. Verify that the test passes on the current code.

## 2. Strategies

- [x] 2.1 In `src/sportsbet/evaluation/_base.py`, add `BaseStaking` as an abstract `BaseEstimator` with
  `compute_stakes`, and `FixedStaking`, `ProportionalStaking` and `KellyStaking` with the defaults and formulas of
  `evaluation/staking` (design D2, D3). Give each a public docstring with `Args`, `Returns`, `Raises` and a doctest.
  Re-export the four from `evaluation/__init__.py`. Verify with tests in `tests/evaluation/test_base.py` for the
  scenarios "The amount on each value bet", "A share of the cash", "Half Kelly", "The cap per bet" and "An incomplete
  strategy", and with the doctests.
- [x] 2.2 In `_check`, accept a number or a `BaseStaking` as `stake`, store `clone(stake)` or
  `FixedStaking(amount=stake)` as `staking_`, check the strategy's parameters with `check_scalar`, and remove `stake_`
  (design D6). Update the `stake` docstrings of `BaseBettor`, `ClassifierBettor` and `OddsComparisonBettor`. Verify
  with the five scenarios of the modified "Cash and stake" requirement of `evaluation/bettors`.
- [x] 2.3 In `_factory.py`, add the three strategies to the namespace of `build_bettor`. Verify with the scenario "A
  bettor with a staking strategy", and with an MCP test that backtests `OddsComparisonBettor(stake=KellyStaking())`
  through the `backtest` tool and gets the staked columns back.

## 3. Bankroll walk and score

- [x] 3.1 Add the private `_predict_value_bets(X, O)`, which returns the probabilities, the latest odds and the value
  bet mask, and make `bet` return its mask (design D5). Verify that the existing `bet` tests pass unchanged.
- [x] 3.2 Add the private `_run_bankroll`, which walks the dates, calls the strategy once per date, checks its result,
  scales the stakes to the cash, stops at zero cash, and returns the stakes and the end-of-day cash (design D4). Verify
  with the scenarios "Stakes scaled down to the cash", "A negative stake", "A stake on a bet that is not a value bet",
  "A strategy of your own" and "The cash runs out".
- [x] 3.3 Make `score` the Sharpe ratio of the staked daily profit from `_run_bankroll` (design D7). Verify with the
  scenario "A fixed stake scores as before" and the score recorded in 1.1.

## 4. Backtest

- [x] 4.1 In `_fit_bet`, run `_run_bankroll` on each test split and compute `Total staked`, `Yield percentage`, `ROI
  percentage`, `Final cash`, `Max drawdown percentage`, `Sharpe ratio` and `Sharpe ratio (unit stakes)` in the column
  order of "Backtest results". Make `BettorGridSearchCV.fit` copy `staking_` instead of `stake_`. Verify with the
  scenarios of "Backtest results", "Backtest metrics", "Staked metrics", "Sharpe ratio columns", "Strategy of the best
  bettor" and "Searching the Kelly fraction", and with the regression test of 1.1.
- [x] 4.2 Declare a `pandera` schema for the backtest results and validate against it in `backtest` before returning
  (design D8). Verify with a test that a results frame with a negative `Total staked` fails validation, and that every
  backtest test still passes.
- [x] 4.3 Add a `Staking` section to `docs/overview/user_guide/bettor.md`. It explains the strategies and the
  day-by-day bankroll, and states the Kelly risk once. It has a runnable example that backtests the same bettor with
  `FixedStaking`, `KellyStaking` and a small strategy of the user's own on the sample data, and prints the staked
  columns. Update the `stake` bullet of the Initialization section. Verify that `pdm run docs build` succeeds in strict
  mode with no secret set.

## 5. Integration

- [x] 5.1 Compare the run time of `pytest tests/evaluation` with the one recorded in 1.1. Verify that the slowdown is
  under about 20 percent, or profile `_run_bankroll` and record why before going on.
- [x] 5.2 Run the full gate in order. Verify the summary lines read `successful` for every session, and that the
  coverage of `evaluation/_base.py` and `evaluation/_model_selection.py` is no lower than before.
- [x] 5.3 Commit as `feat!: stake bets with a strategy in the backtest`, with a `BREAKING CHANGE` footer saying
  `stake_` is replaced by `staking_`. Verify with `git show --stat`.

## Workflow follow-up

- Archive this change once it is reviewed and merged, and confirm that `openspec/specs/evaluation/staking/spec.md`
  carries the Purpose from the delta.
