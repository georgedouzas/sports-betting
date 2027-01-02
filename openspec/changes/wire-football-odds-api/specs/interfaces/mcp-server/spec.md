## MODIFIED Requirements

### Requirement: Data selection arguments
`available_params`, `odds_types`, `extract_train_data` and `extract_exploration_data` SHALL take `stats` (required),
`odds`, `leagues`, `divisions`, `years`, `odds_key_env` (default `ODDS_API_KEY`), the other `odds_` settings of
`build_dataloader` and `aliases`, with the meanings and the forms that `build_dataloader` gives them. Each alias SHALL be
two names separated by `=`, the odds source's name first and the statistics source's name second. No tool SHALL take
`odds_moments`.

#### Scenario: An unknown statistics source
- **WHEN** a client calls `available_params` with `stats='quidditch'`
- **THEN** the call fails with a message that lists `euro_league`, `football_data` and `nba`

### Requirement: Surface parity with the Python API
Each data and model tool SHALL accept every parameter of the Python API it wraps, except `self`, `param_grid`, `key`,
`classifier`, `X`, `Y`, `O` and `bettor`. `extract_train_data` wraps `extract_train_data`, `DataLoader`,
`OddsApiOddsSource`, `OddsRelayOddsSource` and `FootballOddsApiOddsSource`, `extract_exploration_data` wraps `DataLoader` except `odds_type`, and
`backtest` wraps `backtest`. The parameters of the keyed odds sources SHALL be reached with the prefix `odds_`, such as
`odds_bookmakers`, and the `region` of `OddsRelayOddsSource` as the one value of `odds_regions`.

#### Scenario: A new API parameter
- **WHEN** a parameter is added to `DataLoader.extract_train_data` and not to the `extract_train_data` tool
- **THEN** the parity test fails and names the missing parameter

#### Scenario: Sources are configurable
- **WHEN** the input schema of `extract_train_data` is read
- **THEN** it includes `stats`, `odds`, `odds_key_env`, `odds_markets`, `odds_regions`, `odds_bookmakers` and
  `aliases`
- **AND** it has no `odds_moments`

### Requirement: Build a dataloader from source names
`sportsbet.mcp.build_dataloader` SHALL return a `DataLoader` from `stats`, `odds=None`, the lists `leagues`, `divisions`
and `years`, the `odds_` settings of the keyed odds sources, `aliases`, `odds_type` and the four
moments. `stats` SHALL be `football_data`, `euro_league` or `nba`, and `odds` `None`, `football_data`, `odds_api`,
`odds_relay` or `football_odds_api`, the `name` of each source. The non-empty lists SHALL form the `param_grid`, and the times SHALL be read
from text such as `45min`.

#### Scenario: Sources by name
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='football_data', leagues=['England'],
  divisions=[1], years=[2025])`
- **THEN** the dataloader's `stats` is a `FootballDataStatsSource` and its `odds` is a `FootballDataOddsSource`

#### Scenario: A moment from text
- **WHEN** the user calls `build_dataloader(stats='football_data', target_event_time='45min')`
- **THEN** the dataloader's `target_event_time` is `pd.Timedelta('45min')`

### Requirement: Build errors
`build_dataloader` SHALL raise `BuildError`, a subclass of `ValueError`, when `stats` or `odds` names no known source,
when `odds` is a keyed source and the variable named by `odds_key_env` is empty, when an `odds_` setting is given that
`odds` does not take, when `odds='odds_relay'` and `odds_regions` names more than one region, or when an `aliases`
entry is malformed.

#### Scenario: An unknown statistics source
- **WHEN** the user calls `build_dataloader(stats='unknown')`
- **THEN** a `BuildError` is raised whose message contains `is not a statistics source`

#### Scenario: A keyed odds source without its key
- **GIVEN** the variable `ODDS_API_KEY` is unset
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='odds_api')`
- **THEN** a `BuildError` is raised whose message names `ODDS_API_KEY`

#### Scenario: Bookmakers for a source that takes none
- **GIVEN** the variable `ODDS_API_KEY` is set
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='odds_api', odds_bookmakers=['unibet'])`
- **THEN** a `BuildError` is raised whose message names `odds_api` and `odds_bookmakers`

#### Scenario: Settings for a source that takes none
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='football_data', odds_markets=['h2h'])`
- **THEN** a `BuildError` is raised whose message names `football_data` and `odds_markets`

#### Scenario: Opening odds for a source that reads none

- **GIVEN** the variable `ODDS_API_KEY` is set
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='odds_relay', odds_opening=True)`
- **THEN** a `BuildError` is raised whose message names `odds_relay` and `odds_opening`

## ADDED Requirements

### Requirement: Odds settings by source

`odds_markets` SHALL be taken by `odds_api`, `odds_relay` and `football_odds_api`, `odds_regions` by `odds_api` and
`odds_relay`, `odds_bookmakers` by `odds_relay` and `football_odds_api`, and `odds_opening` and `odds_request_interval`
by `football_odds_api`. `build_dataloader` SHALL pass each to the source that takes it, under its name without `odds_`.

#### Scenario: The settings of FootballOddsAPI

- **GIVEN** the variable `SECRET_ODDS` is set
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='football_odds_api', odds_key_env='SECRET_ODDS',
  odds_bookmakers=['bet365'], odds_opening=True, odds_request_interval=7.2)`
- **THEN** the dataloader's `odds` is a `FootballOddsApiOddsSource` with those `bookmakers`, `opening` and
  `request_interval`
