# Design

## Context

`BaseBettor._run_bankroll` computes the probabilities, the latest odds and the value bets of every row at once through
`_predict_value_bets`, then walks the calendar dates and asks `staking_.compute_stakes` for each date's stakes from its
starting cash. `_check_stakes` holds the stakes to the staking contract, and `placed` is the value bets that settle.
`bet` returns the value bets, `score` is the Sharpe ratio of the bankroll, and `backtest` calls `fit` then
`_run_bankroll` on each split. `BettorGridSearchCV` delegates `_predict_proba` and `_predict_refund_proba` to its best
estimator. The MCP tools `backtest` and `fit` build a bettor with `build_bettor`, which already loads a bettor from a
`models.py:NAME` reference, and `bet` loads a pickled bettor.

The Library rule keeps a choice of policy and an interactive loop with the caller. The Toolchain rule asks a new
dependency to be justified and declared. The Structure rule allows one lazy import, of an optional dependency.

## Goals / Non-Goals

**Goals:**

- One override point for a bettor that decides its own bets and stakes, with every existing bettor unchanged.
- A `PolicyBettor` that bets, scores and backtests with no special case in `backtest`, `score` or the MCP tools.
- A Gymnasium environment whose step is the same code `PolicyBettor` runs, so training and betting cannot drift apart.

**Non-Goals:**

- Training a policy, choosing an algorithm, or depending on a learning library such as Stable-Baselines3.
- Returning stakes for fixtures. `bet` keeps returning booleans, and a public stakes method for every bettor is a
  separate change, since it also adds an MCP tool.
- Observing more than one date at a time, or a history of earlier dates. A caller who wants either adds feature columns
  to `X`.
- Random episode starts. A caller splits the data with `TimeSeriesSplit` and builds one environment per split.

## Decisions

### The override point is `_decide_bets(X, O, cash)`

It takes the rows of one date, their latest odds, already selected by `_select_odds`, and the cash at the start of the
date, and returns `(bets, stakes)`. `_run_bankroll` calls it once per date, checks the stakes with the generalized
`_check_stakes`, scales them to the cash, and settles them. `placed` becomes `bets & isfinite(returns)`.

The default runs `_predict_value_bets` on those rows and returns the value bets and, while the cash is above zero and a
value bet exists, the stakes `staking_` sizes, otherwise zeros. That is today's behavior, so `placed`, the unit columns
and every staked metric stay as they are.

`bet(X, O)` runs `_decide_bets` once per date from `init_cash_` and returns the bets. For the default step the value
bets of a row do not depend on the other rows or the cash, so the result equals today's.

Alternatives considered:

- A hook returning stakes alone, with bets as `stakes > 0`. It would change the default path, where a value bet counts
  as placed even when the cash has run out and its stake is zero, so the unit columns of existing backtests would move.
- A policy as a `BaseStaking`. A staking strategy sizes the value bets the bettor already chose, and `_check_stakes`
  refuses a stake off them, so the policy would decide only half of its action.
- Keeping the vectorized path and calling the hook only when a subclass overrides it. Detecting an override is a check
  on the class rather than a contract, and the per-date call costs little, see Risks.

### `PolicyBettor` keeps the estimator surface and raises where it has no answer

`PolicyBettor(policy, max_matches, betting_markets=None, init_cash=10000.0)` subclasses `BaseBettor`. `_fit` learns
nothing beyond the settings `fit` already learns, and the numeric feature columns of `X`, as `feature_names_numeric_`.
`_predict_proba` raises `AttributeError` with a message naming `bet`, and `predict` calls it, so `hasattr(bettor,
'predict_proba')` is false the way scikit-learn reports a method an estimator lacks. The Project Profile asks every
bettor to keep `predict_proba` in its surface, and it is kept, as a method that says what is missing.

`PolicyBettor` takes no `stake`. `_check_cash_and_stake` splits into `_check_cash`, which every bettor runs, and
`_check_stake`, which learns `staking_` and which `PolicyBettor` overrides to check `policy` and `max_matches` instead,
so a `PolicyBettor` learns no `staking_`. `get_params` returns `policy`, `max_matches`, `betting_markets` and
`init_cash`.

`policy` is any callable from an observation to an action. A Stable-Baselines3 model is passed as
`lambda observation: model.predict(observation, deterministic=True)[0]`, and the user guide shows that line. `clone`
deep-copies a callable that is not an estimator, which keeps a grid search over policies working.

### One step, shared

A private module `_policy.py` in `sportsbet.evaluation` holds `_build_observation(X, odds, cash, feature_names,
max_matches)`, `_stake_action(action, mask, odds, cash)` and `PolicyBettor`. `BettingEnv` imports the two functions
from `sportsbet.evaluation`'s private module, which the Surface rule allows inside one package and its subpackages.
Settlement reuses `compute_unit_returns` and the scaling to the cash that `_run_bankroll` already applies, so the env
and the backtest add profit the same way.

### The environment lives in a subpackage behind the `rl` extra

`sportsbet.evaluation.environments` holds `_betting.py` with `BettingEnv(gymnasium.Env)`. The module imports
`gymnasium` at the top inside `try` and raises `ImportError` naming `pip install 'sports-betting[rl]'`, as the MCP
server does for `mcp`. `sportsbet.evaluation` never imports the subpackage, so the bettors need no extra. No lazy
import inside a function is needed.

`gymnasium` is justified as the interface every maintained reinforcement-learning library trains against, so an env
that follows it works with Stable-Baselines3, CleanRL, RLlib and TorchRL unchanged. It installs `numpy`,
`cloudpickle`, `typing-extensions` and `farama-notifications`, of which the first two the library already depends on.

Alternatives considered: a top-level `sportsbet.environments` package would add a layer, which the Project Profile's
layering rule would have to name. Duck-typing the Gymnasium interface without the dependency would break the
wrappers and the environment checker, which test `isinstance(env, gymnasium.Env)`.

### Spaces

- `observation_space`: `Dict(features=Box(-inf, inf, (max_matches, n_features)), odds=Box(0, inf, (max_matches,
  n_markets)), mask=MultiBinary(max_matches), cash=Box(0, inf, (1,)))`, all `float32` except `mask`.
- `action_space`: `Box(0.0, 1.0, (max_matches, n_markets), float32)`.
- Missing features and odds become `0.0`. A zero odds stakes nothing, so a policy cannot bet a missing price.

A fraction of the cash keeps the action bounded whatever the bankroll, which a raw stake would not.

### Reward

`log(cash_after / cash_before)`, the per-step log growth, summed over an episode to the log of the final over the
initial cash, which is what Kelly maximizes. A ruined bankroll gets `log(1e-9 * init_cash / cash_before)` and ends the
episode, a large finite penalty rather than `-inf`, which every learning library refuses.

### MCP parity

No tool changes, and this is a stated position rather than a gap. A `PolicyBettor` written in a file reaches
`backtest` and `fit` through `models.py:BETTOR`, and `bet` through the pickle `fit` saves. The environment is the
training loop's half, and the Library rule keeps that loop with the caller, so it has no tool. The parity test checks
the tools that exist and needs no change.

## Risks / Trade-offs

- [The default path calls `_predict_proba` once per date rather than once per split, which is slower for a classifier
  with a high fixed cost per call.] → Measure `backtest` of `ClassifierBettor(LogisticRegression())` on the England
  sample before and after. If it slows by more than a fifth, the default step reads probabilities computed once for
  the split, through a private cache `_run_bankroll` fills and `_decide_bets` reads.
- [`max_matches` padding wastes observation space on leagues where dates hold few matches.] → The mask lets a policy
  ignore padded rows, and a caller can pass a smaller `max_matches` and drop busy dates.
- [Numeric features only. Team names never reach the policy.] → The caller adds encoded columns to `X`. The guide says
  so.
- [A pickled `PolicyBettor` holds the caller's policy, which may need its own library to load.] → The guide says the
  loading environment needs the policy's library, as it needs a classifier's.

## Migration Plan

Nothing to migrate. Every existing bettor runs the default step, and the backtest of the sample data stays the same,
which a regression test asserts.

## Open Questions

- Whether the Project Profile should say outright that a policy bettor's `predict_proba` raises. The design keeps the
  method in the surface, so no amendment is needed, and the maintainer may still want the sentence.
