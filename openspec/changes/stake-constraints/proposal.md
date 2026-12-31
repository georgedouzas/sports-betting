# Proposal

## Why

A staking strategy returns any non-negative amount, so a backtest stakes 0.37 units on one bet and 2,400 on another,
while a real bookmaker takes a minimum stake, limits the maximum, and takes amounts in whole units (#201). Kelly
staking in particular asks for stakes no account would be allowed, so its backtested growth is not reachable. The only
limit today is that a day's stakes never exceed the cash.

## What Changes

- A new strategy, `ConstrainedStaking(staking, max_stake=None, min_stake=None, stake_increment=None,
  max_exposure=1.0)`, wraps any strategy, the bundled ones or one of the user's, and constrains the stakes it returns.
- It caps each stake at `max_stake`, scales a day's stakes down to `max_exposure` times the cash, rounds each stake
  down to a multiple of `stake_increment`, and then drops any stake below `min_stake`, in that order.
- Its parameters are searchable as nested parameters, as in `{'stake__max_stake': [100, 500]}` or
  `{'stake__staking__fraction': [0.25, 0.5]}`.
- The check of a strategy's stakes moves from the bettor into the staking module, so `ConstrainedStaking` checks the
  stakes of the strategy it wraps with the same messages.
- `build_bettor` offers `ConstrainedStaking` in a model's scope, so the MCP server reaches it.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `evaluation/staking`: a strategy that constrains the stakes of another.
- `interfaces/mcp-server`: `ConstrainedStaking` is in a model expression's scope.

## Impact

- `src/sportsbet/evaluation/_staking.py`, `src/sportsbet/evaluation/_bettor.py`, `src/sportsbet/evaluation/__init__.py`,
  `src/sportsbet/mcp/_builders.py` and their tests.
- `docs/overview/user_guide/bettor.md` (Staking).
- No new dependency.
