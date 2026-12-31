## MODIFIED Requirements

### Requirement: Data selection arguments
`available_params`, `odds_types`, `extract_train_data` and `extract_exploration_data` SHALL take `stats` (required),
`odds`, `leagues`, `divisions`, `years`, `odds_key_env` (default `ODDS_API_KEY`), `odds_markets`, `odds_regions` and
`aliases`, with the meanings and the forms that `build_dataloader` gives them. Each alias SHALL be two names separated
by `=`, the odds source's name first and the statistics source's name second. No tool SHALL take `odds_moments`.

#### Scenario: An unknown statistics source
- **WHEN** a client calls `available_params` with `stats='quidditch'`
- **THEN** the call fails with a message that lists `euro_league`, `football_data`, `mlb`, `nba`, `nfl` and `nhl`

### Requirement: Build a dataloader from source names
`sportsbet.mcp.build_dataloader` SHALL return a `DataLoader` from `stats`, `odds=None`, the lists `leagues`,
`divisions` and `years`, the `odds_` settings of `OddsApiOddsSource`, `aliases`, `odds_type` and the four moments.
`stats` SHALL be `football_data`, `euro_league`, `nba`, `nhl`, `nfl` or `mlb`, and `odds` `None`, `football_data` or
`odds_api`, the `name` of each source. The non-empty lists SHALL form the `param_grid`, and the times SHALL be read
from text such as `45min`.

#### Scenario: Sources by name
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='football_data', leagues=['England'],
  divisions=[1], years=[2025])`
- **THEN** the dataloader's `stats` is a `FootballDataStatsSource` and its `odds` is a `FootballDataOddsSource`

#### Scenario: A hockey source by name
- **WHEN** the user calls `build_dataloader(stats='nhl', years=[2026])`
- **THEN** the dataloader's `stats` is an `NHLStatsSource`

#### Scenario: A moment from text
- **WHEN** the user calls `build_dataloader(stats='football_data', target_event_time='45min')`
- **THEN** the dataloader's `target_event_time` is `pd.Timedelta('45min')`
