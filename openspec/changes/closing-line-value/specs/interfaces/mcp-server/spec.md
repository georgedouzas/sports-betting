## ADDED Requirements

### Requirement: Closing odds in a backtest
The `backtest` tool SHALL take `closing_dataloader`, by default `None`, the path of a second extraction saved by
`extract_train_data`, and pass its `O` as `closing_odds`. `extract_train_data` SHALL take `odds_closing`, by default
`false`, passed as `closing` to `FootballDataOddsSource`, and `build_dataloader` SHALL raise `BuildError` when it is
true for another odds source. The parity test SHALL reach `closing_odds` and `closing` through these names.

#### Scenario: Closing line value from two saved extractions
- **GIVEN** an extraction saved with football-data odds and one saved with `odds_closing=true` over the same selection
- **WHEN** a client backtests a model with `dataloader` the first and `closing_dataloader` the second
- **THEN** each record carries `CLV percentage`

#### Scenario: Closing prices from a source that has none
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='odds_api', odds_closing=True)`
- **THEN** a `BuildError` is raised whose message contains `odds_closing`
