# evaluation/staking Specification

## Purpose

A staking strategy decides how much a bettor stakes on each value bet, from the model's probabilities, the odds and the
cash at hand. The library ships fixed, proportional and Kelly staking, and a base that a user subclasses to write their
own.

## Requirements

### Requirement: Staking contract
`BaseStaking` SHALL be an abstract scikit-learn estimator whose one abstract method,
`compute_stakes(probabilities, odds, value_bets, cash)`, returns the stake of each bet, in the shape of the arrays of
one row per match and one column per market. `check_params()` SHALL raise where a parameter is invalid, and the
bettor's `fit` SHALL call it. A subclass that does not implement `compute_stakes` SHALL raise `TypeError` when
instantiated.

#### Scenario: A strategy of your own
- **GIVEN** a subclass of `BaseStaking` whose `compute_stakes` stakes 1 on every value bet
- **WHEN** the user backtests `OddsComparisonBettor(stake=OneUnit())` on the England sample
- **THEN** `Total staked` of each split equals its `Number of bets`

#### Scenario: An incomplete strategy
- **GIVEN** a subclass of `BaseStaking` that does not implement `compute_stakes`
- **WHEN** the user instantiates it
- **THEN** a `TypeError` is raised whose message contains `Can't instantiate abstract class`

#### Scenario: A strategy checks its parameters
- **WHEN** the user calls `KellyStaking(fraction=2.0).check_params()`
- **THEN** a `ValueError` is raised whose message names `fraction`

### Requirement: Stakes a strategy may return
The stakes a strategy returns SHALL have the shape of `value_bets`, be finite and non-negative, and be zero wherever
`value_bets` is false. Stakes that break any of these SHALL make the backtest and `score` raise `ValueError`, naming the
strategy and the rule broken.

#### Scenario: A negative stake
- **GIVEN** a strategy whose `compute_stakes` returns `-1` on every value bet
- **WHEN** the user backtests a bettor that uses it
- **THEN** a `ValueError` is raised whose message names the strategy and says stakes must not be negative

#### Scenario: A stake on a bet that is not a value bet
- **GIVEN** a strategy whose `compute_stakes` returns `1` on every match and market
- **WHEN** the user backtests a bettor that uses it
- **THEN** a `ValueError` is raised whose message says a stake was placed on a bet that is not a value bet

### Requirement: FixedStaking
`FixedStaking(amount=50.0)` SHALL stake `amount` on each value bet. `amount` MUST be an `int` or a `float` greater than
zero, or the bettor's `fit` SHALL raise `TypeError` or `ValueError`.

#### Scenario: The amount on each value bet
- **WHEN** `FixedStaking(amount=20.0).compute_stakes` is called with value bets `[[True, False], [False, True]]` and
  cash `1000.0`
- **THEN** it returns `[[20.0, 0.0], [0.0, 20.0]]`

### Requirement: ProportionalStaking
`ProportionalStaking(fraction=0.01)` SHALL stake `fraction` times `cash` on each value bet. `fraction` MUST be a number
greater than zero and at most one, or the bettor's `fit` SHALL raise `TypeError` or `ValueError`.

#### Scenario: A share of the cash
- **WHEN** `ProportionalStaking(fraction=0.02).compute_stakes` is called with one value bet and cash `500.0`
- **THEN** the stake of that bet is `10.0`

### Requirement: KellyStaking
`KellyStaking(fraction=0.5, max_fraction=0.1)` SHALL stake, on each value bet with probability `p` and decimal odds
`o`, `cash` times the smaller of `max_fraction` and `fraction * (p * o - 1) / (o - 1)`. It SHALL stake zero where that
amount is not positive. Each parameter MUST be a number greater than zero and at most one, or the bettor's `fit` SHALL
raise `TypeError` or `ValueError`.

#### Scenario: Half Kelly
- **WHEN** `KellyStaking(fraction=0.5, max_fraction=1.0).compute_stakes` is called with one value bet at probability
  `0.5` and odds `3.0`, and cash `1000.0`
- **THEN** the stake of that bet is `125.0`

#### Scenario: The cap per bet
- **WHEN** `KellyStaking(fraction=1.0, max_fraction=0.1).compute_stakes` is called with the same bet and cash
- **THEN** the stake of that bet is `100.0`

### Requirement: A day's stakes never exceed the cash
When the backtest or `score` sizes the bets of one date, it SHALL call the strategy once with every value bet of that
date and the cash at the start of that date. When the stakes add up to more than that cash, it SHALL scale them down in
proportion so they add up to the cash. Once the cash reaches zero, no later bet SHALL be staked.

#### Scenario: Stakes scaled down to the cash
- **GIVEN** a date with two value bets, a strategy that stakes `600.0` on each, and cash `1000.0` at the start of the
  date
- **WHEN** the backtest sizes that date
- **THEN** each bet is staked `500.0`

### Requirement: Strategies are tunable
Each strategy SHALL expose its parameters through `get_params` and `set_params`, so that `BettorGridSearchCV` can
search them as nested parameters of the bettor, as in `{'stake__fraction': [0.25, 0.5]}`, or search over strategies,
as in `{'stake': [FixedStaking(), KellyStaking()]}`.

#### Scenario: Searching the Kelly fraction
- **WHEN** the user fits `BettorGridSearchCV(OddsComparisonBettor(stake=KellyStaking()),
  {'stake__fraction': [0.25, 0.5]}, cv=TimeSeriesSplit(2))` on `X`, `Y` and `O`
- **THEN** `cv_results_['params']` has two entries
- **AND** `staking_` is a `KellyStaking` whose `fraction` is the best one
