# Design

## Context

`BaseStaking.compute_stakes(probabilities, odds, value_bets, cash)` sizes one date's value bets, and the bettor's
`_run_bankroll` calls it once per date. `BaseBettor._check_stakes` then checks the stakes are of the right shape,
finite, non-negative and zero off the value bets, and the bankroll scales a date's stakes down to the cash when they
add up to more. `KellyStaking` already caps each stake at `max_fraction` of the cash. A bettor's `stake` is a number,
which means `FixedStaking`, or a `BaseStaking`, and `build_bettor` puts the three bundled strategies in a model's scope.

## Goals / Non-Goals

**Goals:**

- Stakes a bookmaker would accept, for any strategy, the user's own included.
- Constraints that are searched like any other parameter.

**Non-Goals:**

- Limits per bookmaker, per market or per league. A user with those writes a strategy of their own, and the wrapper
  composes with it.
- Limits that remember earlier days, such as a weekly loss limit. A strategy sees one date at a time by contract.
- Rounding to the nearest increment. Rounding up could break `max_stake` and the cash, so the wrapper rounds down.

## Decisions

### A wrapper strategy, not parameters of every strategy or of the bettor

Constraints on the amount are the same whatever sizes the bet, so one `ConstrainedStaking` wraps any strategy rather
than each strategy growing four parameters and a user's own strategy having none. On the bettor they would split the
sizing between two objects, and a bettor's parameters are about which bets to place. The wrapper is a `BaseStaking`
like the rest, so the bettor, the backtest and the grid search need no change.

### The order is cap, exposure, rounding, minimum

The cap per bet comes first because it is a hard limit. The exposure scaling comes next and can only lower stakes.
Rounding down comes after both, so it never raises a stake above a limit. The minimum comes last, so a stake that
rounding brings below the minimum is dropped rather than placed. With `max_exposure=1.0`, its default, the day's stakes
never exceed the cash, so the bankroll's own scaling never runs and never breaks the rounding.

### The stakes check moves into the staking module

`_check_stakes` checks a strategy's output against the staking contract. The wrapper must check what its inner
strategy returns before it changes it, or a negative stake would be rounded and hidden. The check moves from
`BaseBettor` into `_staking.py` as a private function both use, since the bettor already imports from there and the
staking module imports nothing from the bettor.

### `staking` is a required parameter

The wrapper has nothing to constrain without a strategy, so `staking` has no default. It is stored unchanged and
cloned with the rest when the bettor clones `stake`, as scikit-learn does for a meta-estimator's estimator.

## Risks / Trade-offs

- [A `stake_increment` above `max_stake` rounds every stake to zero] → It is allowed and the backtest shows no bets.
  Refusing it would also refuse an increment chosen for a later, larger cap in a search.
- [The bankroll check runs twice on wrapped stakes] → The checks are vector operations on one date's bets.
