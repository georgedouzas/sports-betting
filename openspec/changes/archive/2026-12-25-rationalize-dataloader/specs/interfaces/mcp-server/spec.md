# Delta for interfaces/mcp-server

## MODIFIED Requirements

### Requirement: extract_train_data
`extract_train_data` SHALL take the data selection arguments, `odds_type`, `target_event_status`, `target_event_time`,
`input_event_status`, `input_event_time` and an optional `output` file path. It SHALL return an object with the records
`X`, `Y` and `O` and the `output` it was given. With `output` it SHALL save there the dataloader and the `X`, `Y` and
`O` it extracted, so `backtest` and `fit` read the training data without downloading it again.

#### Scenario: The training data is extracted and saved
- **WHEN** a client calls `extract_train_data` with a football-data selection, `odds_type='market_average'` and
  `output='loader.pkl'`
- **THEN** `X`, `Y` and `O` are non-empty
- **AND** `output` is `loader.pkl` and the file holds the saved dataloader and its training data

### Requirement: extract_exploration_data
`extract_exploration_data` SHALL take the same arguments as `extract_train_data` except `output` and `odds_type`, and
return an object with the records `X` of the features alone, with no targets and no odds.

#### Scenario: The moment arguments are reachable
- **WHEN** a client reads the input schema of `extract_exploration_data`
- **THEN** it has `target_event_status`, `target_event_time`, `input_event_status` and `input_event_time`
- **AND** it has no `drop_na_thres`

#### Scenario: No odds type
- **WHEN** a client reads the input schema of `extract_exploration_data`
- **THEN** it has no `odds_type`

### Requirement: An agent chooses the moment
`extract_train_data` and `extract_exploration_data` SHALL take `target_event_status`, `target_event_time`,
`input_event_status` and `input_event_time`, so an agent chooses the moment a model bets at. `extract_train_data` and
`fit` SHALL take `output`, so that their results are saved once and read back.

#### Scenario: The moment and output arguments
- **WHEN** a client reads the input schemas
- **THEN** `extract_train_data` has the four moment arguments and `output`
- **AND** `fit` has `output`

### Requirement: Surface parity with the Python API
Each data and model tool SHALL accept every parameter of the Python API it wraps, except `self`, `param_grid`, `key`,
`classifier`, `X`, `Y`, `O` and `bettor`. `extract_train_data` wraps `extract_train_data`, `DataLoader` and `OddsApi`,
`extract_exploration_data` wraps `DataLoader` except `odds_type`, and `backtest` wraps `backtest`. The `OddsApi` parameters SHALL be
reached with the prefix `odds_`, as `odds_key_env`, `odds_markets`, `odds_regions` and `odds_moments`.

#### Scenario: A new API parameter
- **WHEN** a parameter is added to `DataLoader.extract_train_data` and not to the `extract_train_data` tool
- **THEN** the parity test fails and names the missing parameter

#### Scenario: Sources are configurable
- **WHEN** the input schema of `extract_train_data` is read
- **THEN** it includes `stats`, `odds`, `odds_key_env`, `odds_markets`, `odds_regions`, `odds_moments` and `aliases`

### Requirement: Build a dataloader from source names
`sportsbet.mcp.build_dataloader` SHALL return a `DataLoader` from `stats`, `odds=None`, the lists `leagues`,
`divisions` and `years`, the `odds_` settings of `OddsApi`, `aliases`, `odds_type` and the four moments. `stats` SHALL be one of
`football-data`, `euroleague` and `nba`, and `odds` SHALL be `None`, `football-data` or `odds-api`. The non-empty lists
SHALL form the `param_grid`, and the two times SHALL be read from text such as `45min`.

#### Scenario: Sources by name
- **WHEN** the user calls `build_dataloader(stats='football-data', odds='football-data', leagues=['England'],
  divisions=[1], years=[2025])`
- **THEN** the dataloader's `stats` is a `FootballDataStats` and its `odds` is a `FootballDataOdds`

#### Scenario: A moment from text
- **WHEN** the user calls `build_dataloader(stats='football-data', target_event_time='45min')`
- **THEN** the dataloader's `target_event_time` is `pd.Timedelta('45min')`

## REMOVED Requirements

### Requirement: Build extraction settings from text
**Reason**: The moments are constructor arguments of the dataloader and `drop_na_thres` is gone, so the only setting
left for an extraction is `odds_type`, which needs no conversion.
**Migration**: Pass the moments to `build_dataloader`, and `odds_type` to `extract_train_data`.
