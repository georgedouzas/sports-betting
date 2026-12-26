## MODIFIED Requirements

### Requirement: Data selection arguments
`available_params`, `odds_types`, `extract_train_data` and `extract_exploration_data` SHALL take `stats` (required),
`odds`, `leagues`, `divisions`, `years`, `odds_key_env` (default `ODDS_API_KEY`), `odds_markets`, `odds_regions` and
`aliases`, with the meanings and the forms that `build_dataloader` gives them. Each alias SHALL be two names separated
by `=`, the odds source's name first and the statistics source's name second. No tool SHALL take `odds_moments`.

#### Scenario: An unknown statistics source
- **WHEN** a client calls `available_params` with `stats='quidditch'`
- **THEN** the call fails with a message that lists `euroleague`, `football-data` and `nba`

### Requirement: Surface parity with the Python API
Each data and model tool SHALL accept every parameter of the Python API it wraps, except `self`, `param_grid`, `key`,
`classifier`, `X`, `Y`, `O` and `bettor`. `extract_train_data` wraps `extract_train_data`, `DataLoader` and `OddsApi`,
`extract_exploration_data` wraps `DataLoader` except `odds_type`, and `backtest` wraps `backtest`. The `OddsApi` parameters SHALL be
reached with the prefix `odds_`, as `odds_key_env`, `odds_markets` and `odds_regions`.

#### Scenario: A new API parameter
- **WHEN** a parameter is added to `DataLoader.extract_train_data` and not to the `extract_train_data` tool
- **THEN** the parity test fails and names the missing parameter

#### Scenario: Sources are configurable
- **WHEN** the input schema of `extract_train_data` is read
- **THEN** it includes `stats`, `odds`, `odds_key_env`, `odds_markets`, `odds_regions` and `aliases`
- **AND** it has no `odds_moments`

### Requirement: Build errors
`build_dataloader` SHALL raise `BuildError`, a subclass of `ValueError`, when `stats` or `odds` names no known source,
when `odds='odds-api'` and the environment variable named by `odds_key_env` is empty, or when an `aliases` entry is not
two non-empty names joined by `=`.

#### Scenario: An unknown statistics source
- **WHEN** the user calls `build_dataloader(stats='unknown')`
- **THEN** a `BuildError` is raised whose message contains `is not a statistics source`

#### Scenario: A keyed odds source without its key
- **GIVEN** the variable `ODDS_API_KEY` is unset
- **WHEN** the user calls `build_dataloader(stats='football-data', odds='odds-api')`
- **THEN** a `BuildError` is raised whose message names `ODDS_API_KEY`
