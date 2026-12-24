# Delta for sources/football-data

## ADDED Requirements

### Requirement: Football-data period scores

The post-play row of a football-data match SHALL carry `home_score_regulation` and `away_score_regulation` from the
full-time goals, and `home_score_1h` and `away_score_1h` from the half-time goals when the feed has them.

#### Scenario: Half-time goals as a period

- **WHEN** a match was 0 to 2 at half time and 1 to 3 at full time
- **THEN** its post-play `home_score_1h` is 0 and its `home_score_regulation` is 1

### Requirement: Football-data Asian handicap

The Asian handicap prices of a provider SHALL become `spread_home_regulation` and `spread_away_regulation`, with the
feed's home handicap size as `spread_line_regulation`. A match without a handicap size SHALL have no spread prices.

#### Scenario: Asian handicap with its line

- **WHEN** the feed prices a match with `AHh` -0.5, `AvgAHH` 1.95 and `AvgAHA` 1.92
- **THEN** its `market_average` row has `spread_line_regulation` -0.5, `spread_home_regulation` 1.95 and
  `spread_away_regulation` 1.92

## MODIFIED Requirements

### Requirement: Football-data statistics moments

`FootballDataStats.to_snapshots` SHALL return for each played match a `preplay` row at time zero with form features,
an `inplay` row at 45 minutes with the half-time score when the feed has it, and a `postplay` row at time zero with
the full-time score. The in-play and post-play rows MUST carry the running score as `home_score` and `away_score`.
`event_time` is given in minutes.

#### Scenario: Every moment

- **WHEN** the source transforms a season of four played matches with half-time scores
- **THEN** it returns twelve rows with the statuses `preplay`, `inplay` and `postplay`, and the in-play time is 45

#### Scenario: Half-time goals

- **WHEN** a match was 0 to 2 at half time and 1 to 3 at full time
- **THEN** its in-play `home_score` is 0 and its post-play `home_score` is 1

#### Scenario: Wall-clock address

- **WHEN** a match kicks off at `2024-08-10 19:00`
- **THEN** its in-play `date` plus its `event_time` in minutes is `2024-08-10 19:45`

### Requirement: Football-data odds snapshots

`FootballDataOdds.to_snapshots` SHALL return one `preplay` row at time zero per match and provider, for the providers
`market_average` and `market_maximum`, with the prices of the three regulation moneyline markets,
`total_over_regulation` and `total_under_regulation`, and `total_line_regulation` 2.5. A price column the feed lacks or
leaves empty MUST be filled from its closing price column.

#### Scenario: Providers exploded

- **WHEN** the source transforms a season with average and maximum prices
- **THEN** the providers are `market_average` and `market_maximum`, every status is `preplay`, and Arsenal's average
  `moneyline_home_regulation` is 1.80

#### Scenario: Closing price fills the gap

- **WHEN** the feed carries only the closing average columns `AvgCH`, `AvgCD` and `AvgCA`
- **THEN** Arsenal's `market_average` `moneyline_home_regulation` is 1.80
