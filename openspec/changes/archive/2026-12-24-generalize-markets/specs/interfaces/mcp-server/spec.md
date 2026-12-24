# Delta for interfaces/mcp-server

## MODIFIED Requirements

### Requirement: backtest
`backtest` SHALL take `dataloader`, `model`, `cv` (default 3, time-ordered folds), `n_jobs` (default -1) and `verbose`
(default 0). It SHALL backtest the model on the saved training data and return the backtesting results as records.
`model` SHALL be a scikit-learn estimator written as a Python expression or a bettor named as `models.py:BETTOR`.

#### Scenario: The model expression reaches the model
- **WHEN** a client backtests `OddsComparisonBettor(betting_markets=["moneyline_home_regulation"])` and `OddsComparisonBettor()` on the
  same saved dataloader
- **THEN** the first record of the single-market backtest has fewer `Number of bets` than that of the full backtest
