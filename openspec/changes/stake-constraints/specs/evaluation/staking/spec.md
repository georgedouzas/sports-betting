## ADDED Requirements

### Requirement: ConstrainedStaking
`ConstrainedStaking(staking, max_stake=None, min_stake=None, stake_increment=None, max_exposure=1.0)` SHALL return the
stakes of `staking`, a `BaseStaking`, constrained in this order: each stake capped at `max_stake`, the date's stakes
scaled down in proportion to add up to at most `max_exposure` times the cash, each stake rounded down to a multiple of
`stake_increment`, and each stake below `min_stake` set to zero. A parameter that is `None` SHALL apply no constraint.

#### Scenario: A cap per bet
- **GIVEN** a strategy that stakes `600.0` and `50.0` on two value bets
- **WHEN** `ConstrainedStaking` of it with `max_stake=200.0` sizes them with cash `10000.0`
- **THEN** the stakes are `200.0` and `50.0`

#### Scenario: Whole units and a minimum
- **GIVEN** a strategy that stakes `12.7` and `0.6` on two value bets
- **WHEN** `ConstrainedStaking` of it with `stake_increment=1.0` and `min_stake=1.0` sizes them with cash `1000.0`
- **THEN** the stakes are `12.0` and `0.0`

#### Scenario: A share of the cash per day
- **GIVEN** a strategy that stakes `300.0` on each of two value bets
- **WHEN** `ConstrainedStaking` of it with `max_exposure=0.2` sizes them with cash `1000.0`
- **THEN** each stake is `100.0`

### Requirement: ConstrainedStaking parameters
`staking` SHALL be a `BaseStaking`, or `check_params` SHALL raise `TypeError`, and it SHALL call the `check_params` of
`staking`. `max_stake`, `min_stake` and `stake_increment` SHALL be `None` or numbers greater than zero, `max_exposure`
a number greater than zero and at most one, and `min_stake` at most `max_stake`, or `check_params` SHALL raise
`ValueError` or `TypeError` naming the parameter.

#### Scenario: A minimum above the maximum
- **WHEN** the user calls `ConstrainedStaking(FixedStaking(), max_stake=10.0, min_stake=20.0).check_params()`
- **THEN** a `ValueError` is raised whose message names `min_stake` and `max_stake`

#### Scenario: A strategy that is not one
- **WHEN** the user calls `ConstrainedStaking(50.0).check_params()`
- **THEN** a `TypeError` is raised whose message names `staking`

### Requirement: The wrapped strategy keeps the staking contract
`ConstrainedStaking` SHALL check the stakes `staking` returns against "Stakes a strategy may return" before it
constrains them, and SHALL raise the same `ValueError`, naming the wrapped strategy.

#### Scenario: A wrapped strategy that stakes a negative amount
- **GIVEN** a strategy whose `compute_stakes` returns `-1` on every value bet
- **WHEN** the user backtests a bettor whose `stake` is `ConstrainedStaking` of it
- **THEN** a `ValueError` is raised whose message names the wrapped strategy and says stakes must not be negative

### Requirement: Constraints are tunable
`ConstrainedStaking` SHALL expose its parameters and those of `staking` through `get_params` and `set_params`, so that
`BettorGridSearchCV` can search `{'stake__max_stake': [...]}` and `{'stake__staking__fraction': [...]}`.

#### Scenario: Searching the wrapped Kelly fraction
- **WHEN** the user fits `BettorGridSearchCV(OddsComparisonBettor(stake=ConstrainedStaking(KellyStaking(),
  max_stake=100.0)), {'stake__staking__fraction': [0.25, 0.5]}, cv=TimeSeriesSplit(2))` on `X`, `Y` and `O`
- **THEN** `cv_results_['params']` has two entries
