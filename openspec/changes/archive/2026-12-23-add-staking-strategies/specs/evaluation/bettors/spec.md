# Spec Delta

## ADDED Requirements

### Requirement: Staking strategies are in a model's scope
`build_bettor` SHALL evaluate a model expression with `FixedStaking`, `ProportionalStaking` and `KellyStaking` in scope,
beside the estimators and bettors it already offers, so a model written as text can carry a staking strategy.

#### Scenario: A bettor with a staking strategy
- **WHEN** the user calls `build_bettor('OddsComparisonBettor(stake=KellyStaking(fraction=0.5))')`
- **THEN** it returns an `OddsComparisonBettor` whose `stake` is `KellyStaking(fraction=0.5)`

## MODIFIED Requirements

### Requirement: Cash and stake
`init_cash` SHALL default to `10000.0`, and MUST be an `int` or a `float` greater than zero, or `fit` SHALL raise
`TypeError` or `ValueError`. `stake` SHALL default to `50.0`, and MUST be a positive `int` or `float`, or a
`BaseStaking` strategy, or `fit` SHALL raise `TypeError` or `ValueError`. After fit, `init_cash_` SHALL hold the cash
as a float, and `staking_` SHALL hold the strategy, with a number turned into `FixedStaking(amount=stake)`.

#### Scenario: Defaults
- **WHEN** the user fits a bettor with no `init_cash` and no `stake`
- **THEN** `init_cash_` is `10000.0` and `staking_` is `FixedStaking(amount=50.0)`

#### Scenario: A strategy as the stake
- **WHEN** the user fits a bettor with `stake=KellyStaking(fraction=0.25)`
- **THEN** `staking_` is a `KellyStaking` whose `fraction` is `0.25`
- **AND** the bettor's `stake` is still the object the user passed

#### Scenario: A non-positive stake
- **WHEN** the user fits a bettor with `stake=0.0`
- **THEN** a `ValueError` is raised whose message contains `stake == 0.0, must be > 0.0.`

#### Scenario: A stake that is not a number
- **WHEN** the user fits a bettor with `stake='stake'`
- **THEN** a `TypeError` is raised whose message says `stake` must be a number or a `BaseStaking` strategy

#### Scenario: A strategy with an invalid parameter
- **WHEN** the user fits a bettor with `stake=KellyStaking(fraction=2.0)`
- **THEN** a `ValueError` is raised whose message names `fraction`
