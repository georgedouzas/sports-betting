## MODIFIED Requirements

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
