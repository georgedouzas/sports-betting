## MODIFIED Requirements

### Requirement: Staking strategies are in a model's scope
`build_bettor` SHALL evaluate a model expression with `FixedStaking`, `ProportionalStaking`, `KellyStaking` and
`ConstrainedStaking` in scope, beside the estimators and bettors it already offers, so a model written as text can
carry a staking strategy and its constraints.

#### Scenario: A bettor with a staking strategy
- **WHEN** the user calls `build_bettor('OddsComparisonBettor(stake=KellyStaking(fraction=0.5))')`
- **THEN** it returns an `OddsComparisonBettor` whose `stake` is `KellyStaking(fraction=0.5)`

#### Scenario: A bettor with constrained stakes
- **WHEN** the user calls `build_bettor('OddsComparisonBettor(stake=ConstrainedStaking(KellyStaking(), max_stake=100))')`
- **THEN** it returns an `OddsComparisonBettor` whose `stake` is a `ConstrainedStaking` with `max_stake` 100
