# Spec Delta

## ADDED Requirements

### Requirement: Football-data counts

`FootballDataStatsSource.get_data` SHALL carry on each post-play row the counts the feed records for both teams,
`corners`, `shots`, `shots_on_target`, `fouls`, `yellow_cards` and `red_cards`, as the running count
`home_<statistic>` and `away_<statistic>` and as the regulation count `home_<statistic>_regulation` and
`away_<statistic>_regulation`. A statistic a season's feed does not record SHALL be absent from that season, and a
match the feed leaves without it SHALL be missing.

#### Scenario: Corners of a match

- **WHEN** the feed records 6 home and 5 away corners for a played match
- **THEN** its post-play row has `home_corners` 6, `home_corners_regulation` 6, `away_corners` 5 and
  `away_corners_regulation` 5

#### Scenario: A season without counts

- **WHEN** a season's feed records the goals and no corners
- **THEN** its rows carry no corners column
