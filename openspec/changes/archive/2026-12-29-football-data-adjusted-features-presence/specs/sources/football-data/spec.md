## MODIFIED Requirements

### Requirement: Football-data form features

Every row of a match SHALL carry, for the home and the away team, the mean over all earlier matches of the season
(`_avg`) and over the last three earlier played matches (`_latest_avg`) of `league_points`, `adj_league_points`,
`score_for`, `score_against`, `adj_score_for` and `adj_score_against`, such as `home_league_points_avg`, never
including its own match. Only played matches and the numbers the feed carries SHALL count.

#### Scenario: First match has no form

- **WHEN** the source transforms a season whose first match is Arsenal at home
- **THEN** that match's `home_league_points_avg` is missing

#### Scenario: Form from the earlier match

- **WHEN** Chelsea lost its first match and then plays at home
- **THEN** that pre-play `home_league_points_avg` is 0

#### Scenario: Form on every moment

- **WHEN** Chelsea lost its first match and then plays at home
- **THEN** the `preplay`, `inplay` and `postplay` rows of that match all carry `home_league_points_avg` 0

#### Scenario: Adjusted goals count each statistic once

- **GIVEN** a team that in its first match scored 2 goals with 1 red card, 2 yellow cards, 5 shots on target, 10 shots
  and 4 corners
- **WHEN** the source transforms the season
- **THEN** the `adj_score_for` average that team carries into its second match is 3.84

#### Scenario: A season without match statistics

- **GIVEN** a season file with goals but no shots, shots on target, corners or cards
- **WHEN** the source transforms the season
- **THEN** a team's second match carries its `score_for` average

#### Scenario: An upcoming match adds no form

- **GIVEN** a team that won its only played match and has two upcoming fixtures
- **WHEN** the source transforms the season with its fixtures
- **THEN** both upcoming matches carry a `league_points` average of 3 and a `score_for` average of that win's goals

#### Scenario: The last three played matches

- **GIVEN** a team that scored 1, 2 and 3 goals in its three played matches and has two upcoming fixtures
- **WHEN** the source transforms the season with its fixtures
- **THEN** both upcoming matches carry a `score_for_latest_avg` of 2

## ADDED Requirements

### Requirement: Football-data adjusted features only where they exist

A season in which no match has an adjusted score SHALL carry no `adj_` form feature. A selection that mixes it with a
season that has them SHALL keep the `adj_` columns, missing on the rows of the season without them.

#### Scenario: A season without match statistics has no adjusted features

- **GIVEN** a season file with goals but no shots, shots on target, corners or cards
- **WHEN** the source transforms the season
- **THEN** the snapshots have no `adj_` feature column

#### Scenario: Mixed seasons keep the adjusted features where they exist

- **GIVEN** one season file with shots, shots on target, corners and cards, and one with goals alone
- **WHEN** the source transforms both seasons
- **THEN** the snapshots carry `home_adj_score_for_avg`, missing on every row of the season with goals alone
