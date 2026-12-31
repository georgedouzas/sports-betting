# Tasks

## 1. The step a bettor decides each date

- [ ] 1.1 Record the backtest of `OddsComparisonBettor(alpha=0.03)` and of `ClassifierBettor(LogisticRegression())` on
  the England sample with `cv=TimeSeriesSplit(2)`, results and wall time, as the baseline for 1.4 and 1.5
- [ ] 1.2 Add `_decide_bets(X, O, cash)` to `BaseBettor` with the default of design "The override point", and make
  `_run_bankroll` call it per date, scale to the cash and set `placed` from its bets; verify `tests/evaluation` passes
  unchanged
- [ ] 1.3 Generalize `_check_stakes` to the bets a step returns, with the messages of "Stakes a bettor decides", and
  make `bet` run the step per date from `init_cash_`; verify with tests in `tests/evaluation/test_bettor.py` for a
  negative stake, a stake on a bet not taken, and a subclass that stakes the home moneyline
- [ ] 1.4 Add a regression test that the baseline backtest of 1.1 is unchanged, and verify it passes
- [ ] 1.5 Compare the `ClassifierBettor` wall time with 1.1, and add the probability cache of design "Risks" if it
  slows by more than a fifth; verify the regression test still passes
- [ ] 1.6 Split `_check_cash_and_stake` into `_check_cash` and `_check_stake`, and make `BettorGridSearchCV` delegate
  `_decide_bets` to its best estimator; verify with a test in `tests/evaluation/test_search.py`
- [ ] 1.7 Update the `BaseBettor` docstring for the new override and the "Implementation" section of
  `docs/overview/user_guide/bettor.md`; verify the strict docs build passes

## 2. PolicyBettor

- [ ] 2.1 Write `src/sportsbet/evaluation/_policy.py` with `_build_observation`, `_stake_action` and `PolicyBettor`,
  re-export `PolicyBettor` from `sportsbet.evaluation`, and give it a doctest with a fixed policy on the England sample;
  verify the doctest passes
- [ ] 2.2 Test in `tests/evaluation/test_policy.py` the fixed policy's bets, its backtest, its parameter errors, a date
  with more rows than `max_matches`, a malformed action, `predict_proba` raising `AttributeError`, fixtures bets from
  `init_cash_`, and save and load; verify they pass
- [ ] 2.3 Test that a `PolicyBettor` written in a file reaches the MCP `backtest`, `fit` and `bet` tools through
  `models.py:BETTOR` in `tests/mcp/test_server.py`; verify it passes

## 3. BettingEnv

- [ ] 3.1 Add the `rl` extra with `gymnasium` to `pyproject.toml`, add `gymnasium` to the `tests` and `docs` groups,
  and install `-G rl` in the nox `tests` and `docs` sessions; verify `pdm lock` and `pip-audit` pass
- [ ] 3.2 Write `src/sportsbet/evaluation/environments/__init__.py` and `_betting.py` with `BettingEnv`, its spaces,
  `reset`, `step`, its reward and its end, through the shared functions of 2.1; verify
  `gymnasium.utils.env_checker.check_env` passes on the England sample
- [ ] 3.3 Test in `tests/evaluation/environments/test_betting.py` the default `max_matches`, the observation padding
  and text columns, stakes scaled to the cash, an unsettled bet, the rewards, ruin, one episode, reset, the import
  error without `gymnasium`, and the parity of a fixed policy's episode cash with the bettor's `Final cash`; verify
  they pass
- [ ] 3.4 Add a "Reinforcement learning" section to `docs/overview/user_guide/bettor.md` with an executed example that
  steps the environment with a fixed policy and backtests the same policy as a `PolicyBettor`, and the line that wraps
  a Stable-Baselines3 model; verify the strict docs build passes with no secret

## 4. Integration

- [ ] 4.1 Run the full gate in order, formatting twice, checks, the strict docs build and tests on 3.12, 3.13 and 3.14;
  verify every nox session summary line reads successful

## Workflow follow-up

- Archive the change once the gate is green and the maintainer has reviewed it.
