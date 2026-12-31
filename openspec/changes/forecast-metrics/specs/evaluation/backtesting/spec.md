## MODIFIED Requirements

### Requirement: Backtest results
The results SHALL be indexed by `Training start`, `Training end`, `Testing start` and `Testing end`, as dates. The
columns SHALL be `Number of betting days`, `Number of bets`, `Yield percentage per bet`, `Total staked`, `Yield
percentage`, `ROI percentage`, `Final cash`, `Max drawdown percentage`, `Sharpe ratio` and `Sharpe ratio (unit
stakes)`, then the columns of "Forecast metrics", then `Number of bets ({market})` and `Yield percentage per bet
({market})` for each selected market.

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

#### Scenario: Forecast columns after the Sharpe ratios
- **WHEN** the user backtests a bettor on the England sample
- **THEN** the columns after `Sharpe ratio (unit stakes)` are `Log loss`, `Log loss of the odds`, `Brier score`,
  `Brier score of the odds` and `Calibration error`

## ADDED Requirements

### Requirement: Forecast metrics
For each split, `Log loss` and `Brier score` SHALL be the mean log loss and the mean squared error of the bettor's win
probabilities against the plain outcomes, and `Log loss of the odds` and `Brier score of the odds` the same for the
margin-free probabilities of the latest odds, as `compute_implied_probabilities` gives them. Each SHALL be rounded to
four decimals, and missing where the split has no plain outcome.

#### Scenario: A known Brier score
- **GIVEN** a test split of two matches and one market, with win probabilities 0.8 and 0.4 and outcomes won and lost
- **WHEN** the backtest scores it
- **THEN** its `Brier score` is `0.1`

#### Scenario: A split without a plain outcome
- **GIVEN** a test split whose every outcome of the selected markets is void
- **WHEN** the backtest scores it
- **THEN** its `Log loss`, `Brier score` and `Calibration error` are missing

### Requirement: Plain outcomes
A plain outcome SHALL be a test match and selected market whose settled value is 1, won, or 0, lost, whose bettor
probability is finite and whose latest odds are present. A void or half-settled value, or a missing one, SHALL be left
out of every forecast metric, so the model and the odds are scored on the same outcomes.

#### Scenario: A push is left out
- **GIVEN** a test split of two outcomes of `total_over_regulation`, one won at probability 0.8 and one void
- **WHEN** the backtest scores it
- **THEN** its `Brier score` is `0.04`

### Requirement: Calibration error
`Calibration error` SHALL be the expected calibration error of the bettor's win probabilities over ten equal-width
bins from 0 to 1: the sum over the bins of the share of plain outcomes in the bin times the absolute difference between
the bin's win rate and its mean probability. It SHALL be rounded to four decimals.

#### Scenario: A perfectly calibrated bin
- **GIVEN** a test split of four outcomes, all at probability 0.5, two won and two lost
- **WHEN** the backtest scores it
- **THEN** its `Calibration error` is `0.0`
