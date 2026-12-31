## MODIFIED Requirements

### Requirement: Build errors
`build_dataloader` SHALL raise `BuildError`, a subclass of `ValueError`, when `stats` or `odds` names no known source,
when `odds` is `odds_api` or `odds_relay` and the variable named by `odds_key_env` is empty, when `odds_markets` or
`odds_regions` is given and `odds` is `football_data`, when `odds='odds_relay'` and `odds_regions` names more than one
region, when `odds_bookmakers` is given and `odds` is not `odds_relay`, or when an `aliases` entry is malformed.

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
