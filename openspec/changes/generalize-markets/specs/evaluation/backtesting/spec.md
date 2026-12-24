# Delta for evaluation/backtesting

## MODIFIED Requirements

### Requirement: Backtest metrics
A bet's unit return SHALL be that of its settled value, as `compute_unit_returns` gives it, so a void bet returns zero.
`Number of betting days` SHALL count distinct test dates, and `Number of bets` the value bets, void ones included.
`Yield percentage per bet` SHALL be 100 times the mean unit return, rounded to one decimal, and zero with no bets.
`ROI percentage` and `Final cash` SHALL be the staked metrics of "Staked metrics".

#### Scenario: Metrics are present
- **WHEN** the user backtests an `OddsComparisonBettor(alpha=0.03)` on the England sample
- **THEN** the results contain `Number of bets` and `Yield percentage per bet`

#### Scenario: A push returns the stake
- **GIVEN** a value bet on `total_over_regulation` at odds 1.9 that settles void
- **WHEN** the backtest scores it
- **THEN** its unit return is zero

### Requirement: Backtest results
The results SHALL be indexed by `Training start`, `Training end`, `Testing start` and `Testing end`, as dates. The
columns SHALL be `Number of betting days`, `Number of bets`, `Yield percentage per bet`, `Total staked`, `Yield
percentage`, `ROI percentage`, `Final cash`, `Max drawdown percentage`, `Sharpe ratio` and `Sharpe ratio (unit
stakes)`, then `Number of bets ({market})` and `Yield percentage per bet ({market})` for each selected market.

#### Scenario: Result columns for three markets
- **GIVEN** a bettor with `betting_markets=['moneyline_home_regulation', 'moneyline_draw_regulation', 'moneyline_away_regulation']`
- **WHEN** the user calls `backtest(bettor, X, Y, O, cv=TimeSeriesSplit(2), n_jobs=1)`
- **THEN** the index names are `['Training start', 'Training end', 'Testing start', 'Testing end']`
- **AND** the columns end with `Number of bets (moneyline_home_regulation)`, `Number of bets (moneyline_draw_regulation)`, `Number of bets (moneyline_away_regulation)`,
  `Yield percentage per bet (moneyline_home_regulation)`, `Yield percentage per bet (moneyline_draw_regulation)` and `Yield percentage per bet (moneyline_away_regulation)`

#### Scenario: Staked and unit columns side by side
- **WHEN** the user backtests a bettor with `stake=KellyStaking()`
- **THEN** the columns include `Yield percentage per bet`, `Yield percentage`, `Sharpe ratio` and `Sharpe ratio (unit
  stakes)`

### Requirement: Grid search exposes the best bettor
After fit with refit, the search SHALL copy `init_cash_`, `staking_`, `betting_markets_` and `feature_names_out_` from
`best_estimator_`, and SHALL set `feature_names_odds_` when `O` is given. `predict_proba`, `predict` and `bet` SHALL
delegate to `best_estimator_` and SHALL raise `NotFittedError` before fit. `classes_` SHALL raise `AttributeError`
before fit.

#### Scenario: Markets of the best bettor
- **GIVEN** a search over `betting_markets` in `[None, ['moneyline_draw_regulation'], ['moneyline_home_regulation', 'moneyline_away_regulation']]` with `TimeSeriesSplit(2)`
- **WHEN** the user fits it on `X`, `Y` and `O`
- **THEN** `n_splits_` is 2
- **AND** `betting_markets_` and `feature_names_out_` equal those of `best_estimator_`
- **AND** `cv_results_['params']` has three entries

#### Scenario: Strategy of the best bettor
- **GIVEN** a search over `stake` in `[FixedStaking(), KellyStaking()]`
- **WHEN** the user fits it on `X`, `Y` and `O`
- **THEN** `staking_` equals the `staking_` of `best_estimator_`
