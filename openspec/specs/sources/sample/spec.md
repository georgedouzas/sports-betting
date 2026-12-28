# sources/sample Specification

## Purpose

Defines `SampleSoccerStatsSource` and `SampleSoccerOddsSource`, the frozen soccer season bundled with the library so that examples
and tests run offline with the same interface as the network sources.

## Requirements

### Requirement: Sample source identity

`SampleSoccerStatsSource` and `SampleSoccerOddsSource` SHALL share the name `sample_soccer` and the sport `soccer`, one a
statistics and the other an odds source by their base class. Since the two share a name, a dataloader pairing them
treats the odds as already carrying the identity of the statistics.

#### Scenario: Statistics identity

- **WHEN** a user reads `name` and `sport` of `SampleSoccerStatsSource()`
- **THEN** they are `sample_soccer` and `soccer`
- **AND** it is a `BaseStatsSource`

#### Scenario: Odds identity

- **WHEN** a user reads `name` and `sport` of `SampleSoccerOddsSource()`
- **THEN** they are `sample_soccer` and `soccer`
- **AND** it is a `BaseOddsSource`

### Requirement: Fixed catalogue

The sample sources SHALL hold exactly the England and Spain first divisions of the 2024 season, known without reading
anything.

#### Scenario: Catalogue without the network

- **WHEN** a user reads the `params` of the items of `SampleSoccerStatsSource()`
- **THEN** they are `[{'league': 'England', 'division': 1, 'year': 2024}, {'league': 'Spain', 'division': 1,
  'year': 2024}]`

### Requirement: Sample statistics snapshots

`SampleSoccerStatsSource.get_data` SHALL return, for each of the 380 matches of a league, a `preplay` row at time zero,
an `inplay` row at 45 minutes with the half-time score, and a `postplay` row at time zero with the full-time score.
Every row MUST carry `home_league_points_avg` and `away_league_points_avg`. The in-play and post-play rows MUST carry
`home_score` and `away_score`, and the post-play row `home_score_regulation` and `away_score_regulation`.

#### Scenario: Three moments

- **WHEN** a user reads the England 2024 statistics with `get_data`
- **THEN** the event statuses are `inplay`, `postplay` and `preplay`

#### Scenario: Form on every moment

- **WHEN** a user reads the England 2024 statistics with `get_data`
- **THEN** the three rows of each match carry the same `home_league_points_avg`

### Requirement: Sample odds snapshots

`SampleSoccerOddsSource.get_data` SHALL return one `preplay` row at time zero per match and provider, for the providers
`market_average` and `market_maximum`, with the prices of `moneyline_home_regulation`, `moneyline_draw_regulation`,
`moneyline_away_regulation`, `total_over_regulation` and `total_under_regulation`, and `total_line_regulation` 2.5.

#### Scenario: Two providers

- **WHEN** a user reads the England 2024 odds with `get_data`
- **THEN** the providers are `market_average` and `market_maximum`

### Requirement: Sample snapshot types

The sample sources SHALL return `date` as a UTC timestamp and `event_time` as whole minutes, an integer. Given no
items, they MUST return an empty data frame.

#### Scenario: No payloads

- **WHEN** a user calls `SampleSoccerStatsSource().get_data(items=[])`
- **THEN** it returns an empty data frame

#### Scenario: Half-time in minutes

- **WHEN** a user reads the England 2024 statistics with `get_data`
- **THEN** the in-play `event_time` is 45 and the pre-play `event_time` is 0

### Requirement: Sample pairing

The sample statistics and odds SHALL name their teams the same way, so `resolve_odds` keeps every sample odds row.

#### Scenario: All odds resolved

- **WHEN** a user resolves the snapshots of both sample seasons with `resolve_odds`
- **THEN** the result has as many rows as the odds snapshots

### Requirement: Bundled items

`get_items()` SHALL return one item per bundled season, at the `file://` URL of the gzip compressed CSV file shipped in
the package, named `<league>_<division>_<year>_stats` for `SampleSoccerStatsSource` and `<league>_<division>_<year>_odds` for
`SampleSoccerOddsSource`, with `params` naming its season.

#### Scenario: Odds item

- **WHEN** a user calls `SampleSoccerOddsSource().get_items()`
- **THEN** its first item's URL ends in `England_1_2024_odds.csv.gz`
