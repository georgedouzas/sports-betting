## MODIFIED Requirements

### Requirement: Backtest splits forward in time
`backtest` SHALL sort the rows by date, keeping the order of rows that share a date, and split them with `cv`, where
`None` means `TimeSeriesSplit()` with its default five splits. For each split it SHALL fit the bettor on the training
rows with their odds and bet on the test rows. It SHALL run the splits in parallel on `n_jobs` workers, where `-1`
means every processor, logging at `verbose`.

#### Scenario: One result per split
- **WHEN** the user calls `backtest(bettor, X, Y, O, cv=TimeSeriesSplit(3))` with a `ClassifierBettor` or an
  `OddsComparisonBettor`
- **THEN** it returns a DataFrame with three rows

#### Scenario: Rows sharing a date keep their order
- **GIVEN** data in date order in which many matches share a kick-off time
- **WHEN** the user backtests a bettor with `TimeSeriesSplit(3)`
- **THEN** each split's number of bets equals that of the bettor fitted and betting on the rows `cv.split(X)` gives
