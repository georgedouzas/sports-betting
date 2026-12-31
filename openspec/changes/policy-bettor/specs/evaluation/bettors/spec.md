## ADDED Requirements

### Requirement: A bettor decides the bets of a date
A bettor SHALL decide each date through one step that takes the rows of that date, their latest odds and the cash at
its start, and returns which bets it takes and the stake of each, both of shape `(rows, selected markets)`. By default
the bets SHALL be the value bets and the stakes SHALL be what `staking_` sizes, zero once the cash is zero.

#### Scenario: The default step keeps today's bets
- **GIVEN** `OddsComparisonBettor(alpha=0.03)` fitted on the England sample
- **WHEN** the user backtests it with `cv=TimeSeriesSplit(2)`
- **THEN** the results equal those of the same backtest before this change

#### Scenario: A bettor that decides its own stakes
- **GIVEN** a subclass that overrides the step to stake `10.0` on the home moneyline of every row
- **WHEN** the user calls `bet(X, O)` on the England sample
- **THEN** every row bets the home moneyline and no other market

### Requirement: Stakes a bettor decides
The stakes a step returns SHALL be numbers of the shape of its bets, finite, not negative, and zero wherever the bets
are false, or `bet`, `score` and `backtest` SHALL raise `ValueError` naming the bettor and the broken condition. When a
date's stakes add up to more than its starting cash, they SHALL be scaled down in proportion to the cash.

#### Scenario: A negative stake
- **GIVEN** a subclass whose step returns a stake of `-1.0`
- **WHEN** the user backtests it
- **THEN** a `ValueError` is raised whose message contains `must not be negative`

#### Scenario: A stake on a bet not taken
- **GIVEN** a subclass whose step stakes `5.0` on a bet it returns as not taken
- **WHEN** the user backtests it
- **THEN** a `ValueError` is raised whose message contains `zero wherever the bets are false`

### Requirement: PolicyBettor
`PolicyBettor(policy, max_matches, betting_markets=None, init_cash=10000.0)` SHALL be a bettor whose step builds the
observation of "Observation" in `evaluation/betting-environment` for each date, calls `policy(observation)`, and
stakes each action fraction times the cash. Its bets SHALL be where the stake is above zero. It SHALL take no `stake`.

#### Scenario: A fixed policy
- **GIVEN** a policy that returns `0.01` for the home moneyline of every real match and `0.0` elsewhere
- **WHEN** the user fits a `PolicyBettor` with `max_matches=10` on the England sample and calls `bet(X, O)`
- **THEN** every row bets the home moneyline and no other market

#### Scenario: Backtested like any bettor
- **GIVEN** the same `PolicyBettor`
- **WHEN** the user calls `backtest(bettor, X, Y, O, cv=TimeSeriesSplit(2))`
- **THEN** the results pass the backtest results schema and `Total staked` is above zero

### Requirement: PolicyBettor parameters
`fit` SHALL raise `TypeError` when `policy` is not callable, and `TypeError` or `ValueError` when `max_matches` is not a
positive `int`. A date with more rows than `max_matches` SHALL raise `ValueError` naming the date and its row count.
An action whose shape is not `(max_matches, selected markets)`, or a value outside `[0, 1]`, SHALL raise `ValueError`.

#### Scenario: Too many matches on a date
- **GIVEN** a `PolicyBettor` with `max_matches=1` fitted on the England sample
- **WHEN** the user calls `bet(X, O)` on data with two matches on one date
- **THEN** a `ValueError` is raised naming that date and `2`

#### Scenario: A policy that is not callable
- **WHEN** the user fits `PolicyBettor(policy=0.5, max_matches=10)`
- **THEN** a `TypeError` is raised

### Requirement: PolicyBettor predicts no probabilities
`PolicyBettor.predict_proba` and `PolicyBettor.predict` SHALL raise `AttributeError` whose message says a policy
bettor predicts no probabilities and names `bet`, so `hasattr` reports neither method. `score`, `bet` and `backtest`
SHALL work without them.

#### Scenario: Asking for probabilities
- **GIVEN** a fitted `PolicyBettor`
- **WHEN** the user calls `predict_proba(X, O)`
- **THEN** an `AttributeError` is raised whose message contains `bet`

### Requirement: Fixtures bets of a policy bettor
`bet(X, O)` of a `PolicyBettor` SHALL decide each date of `X` from `init_cash_`, since the results of earlier dates are
not known when it bets.

#### Scenario: Two fixture dates
- **GIVEN** a fitted `PolicyBettor` and fixtures on two dates
- **WHEN** the user calls `bet(X, O)`
- **THEN** the policy sees a cash of `init_cash_` on both dates

### Requirement: A grid search bets as its best bettor
`BettorGridSearchCV` SHALL decide each date through its best bettor's step, so a search over `PolicyBettor` candidates
bets, scores and backtests as the best candidate does.

#### Scenario: A search over policies
- **GIVEN** `BettorGridSearchCV(PolicyBettor(policy_a, max_matches=10), {'policy': [policy_a, policy_b]})`
- **WHEN** the user fits it on the England sample and calls `bet(X, O)`
- **THEN** the bets equal those of the best candidate
