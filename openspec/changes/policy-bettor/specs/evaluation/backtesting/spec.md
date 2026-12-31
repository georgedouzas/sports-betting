## ADDED Requirements

### Requirement: The bankroll reads the bets a bettor decides
On each test date, the backtest and `score` SHALL take the bets and the stakes from the bettor's step of "A bettor
decides the bets of a date" in `evaluation/bettors`, given the cash at the start of that date. `Number of bets` and the
unit columns SHALL count the bets the step takes that settle, and `Sharpe ratio (unit stakes)` SHALL stake one on each.

#### Scenario: A policy bettor's unit columns
- **GIVEN** a `PolicyBettor` whose policy stakes the home moneyline of every real match
- **WHEN** the user backtests it on the England sample with `cv=TimeSeriesSplit(2)`
- **THEN** each split's `Number of bets` equals the number of settled home moneylines in its test dates

#### Scenario: The cash a policy sees
- **GIVEN** a `PolicyBettor` whose first staked bet of a split loses all the cash
- **WHEN** the user backtests it
- **THEN** the policy sees a cash of `0.0` on every later date of that split and nothing more is staked
