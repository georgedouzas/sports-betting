## ADDED Requirements

### Requirement: Resampling a backtest
The `backtest` tool SHALL take `n_resamples` (default 0), `confidence_level` (default 0.95) and `random_state`
(default `None`, or an integer), and pass them to `backtest`, so its records carry the bounds the Python API reports.

#### Scenario: Bounds from the tool
- **WHEN** a client backtests `OddsComparisonBettor()` on a saved dataloader with `n_resamples=200` and
  `random_state=0`
- **THEN** each record carries `Yield percentage lower bound` and `Yield percentage upper bound`
