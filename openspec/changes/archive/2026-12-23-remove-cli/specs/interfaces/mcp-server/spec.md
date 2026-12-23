# Spec Delta

## ADDED Requirements

### Requirement: Surface parity with the Python API
Each data and model tool SHALL accept every parameter of the Python API it wraps, except `self`, `param_grid`, `key`,
`classifier`, `X`, `Y`, `O` and `bettor`. `extract_train_data` wraps `extract_train_data`, `DataLoader` and `OddsApi`,
and `extract_exploration_data` wraps `extract_exploration_data`. `backtest` wraps `backtest`. The `OddsApi` parameters
`key_env`, `markets`, `regions` and `moments` SHALL be reached as `odds_key_env`, `odds_markets`, `odds_regions` and
`odds_moments`.

#### Scenario: A new API parameter
- **WHEN** a parameter is added to `BaseDataLoader.extract_train_data` and not to the `extract_train_data` tool
- **THEN** the parity test fails and names the missing parameter

#### Scenario: Sources are configurable
- **WHEN** the input schema of `extract_train_data` is read
- **THEN** it includes `stats`, `odds`, `odds_key_env`, `odds_markets`, `odds_regions`, `odds_moments` and `aliases`

## REMOVED Requirements

### Requirement: Surface parity with the command line
**Reason**: The command line is removed, so the tools are held to the Python API instead.
**Migration**: See "Surface parity with the Python API".
