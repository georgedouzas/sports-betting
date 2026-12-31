# Spec Delta

## MODIFIED Requirements

### Requirement: Data selection arguments
`available_params`, `odds_types`, `extract_train_data` and `extract_exploration_data` SHALL take `stats` (required),
`odds`, `leagues`, `divisions`, `years`, `odds_key_env` (default `ODDS_API_KEY`), `odds_markets`, `odds_regions`,
`aliases` and `weighted_statistics`, with the meanings and forms `build_dataloader` gives them. Each alias SHALL be two
names joined by `=`, the odds source's name first. No tool SHALL take `odds_moments`.

#### Scenario: An unknown statistics source
- **WHEN** a client calls `available_params` with `stats='quidditch'`
- **THEN** the call fails with a message that lists `euro_league`, `football_data` and `nba`

#### Scenario: Weighted statistics from a client
- **WHEN** a client calls `extract_train_data` with a football-data selection and
  `weighted_statistics={'booking_points': {'yellow_cards': 10, 'red_cards': 25}}`
- **THEN** the dataloader it builds has those `weighted_statistics`

### Requirement: Build a dataloader from source names
`sportsbet.mcp.build_dataloader` SHALL return a `DataLoader` from `stats`, `odds=None`, the lists `leagues`,
`divisions` and `years`, the `odds_` settings of `OddsApiOddsSource`, `aliases`, `weighted_statistics`, `odds_type`
and the four moments. `stats` SHALL be `football_data`, `euro_league` or `nba`, and `odds` `None`, `football_data` or
`odds_api`. The non-empty lists SHALL form the `param_grid`, and times SHALL be read from text such as `45min`.

#### Scenario: Sources by name
- **WHEN** the user calls `build_dataloader(stats='football_data', odds='football_data', leagues=['England'],
  divisions=[1], years=[2025])`
- **THEN** the dataloader's `stats` is a `FootballDataStatsSource` and its `odds` is a `FootballDataOddsSource`

#### Scenario: A moment from text
- **WHEN** the user calls `build_dataloader(stats='football_data', target_event_time='45min')`
- **THEN** the dataloader's `target_event_time` is `pd.Timedelta('45min')`

#### Scenario: Weighted statistics passed through
- **WHEN** the user calls `build_dataloader(stats='football_data', weighted_statistics={'cards': {'yellow_cards': 1,
  'red_cards': 2}})`
- **THEN** the dataloader's `weighted_statistics` is that mapping, unchanged
