## MODIFIED Requirements

### Requirement: Football-data statistics moments

`FootballDataStatsSource.get_data` SHALL return for each played match a `preplay` row at time zero, an `inplay` row at
45 minutes with the half-time score when the feed has it, and a `postplay` row at time zero with the full-time score.
The in-play and post-play rows MUST carry the running score as `home_score` and `away_score`. The feed's matches are
league matches with no extra time, so the full-time score is the whole match.

#### Scenario: Every moment

- **WHEN** the source gets the data of a season of four played matches with half-time scores
- **THEN** it returns twelve rows with the statuses `preplay`, `inplay` and `postplay`, and the in-play time is 45

#### Scenario: Half-time goals

- **WHEN** a match was 0 to 2 at half time and 1 to 3 at full time
- **THEN** its in-play `home_score` is 0 and its post-play `home_score` is 1

#### Scenario: Wall-clock address

- **WHEN** a match kicks off at `2024-08-10 19:00`
- **THEN** its in-play `date` plus its `event_time` in minutes is `2024-08-10 19:45`

### Requirement: Football-data form features

Every row of a match SHALL carry, for the home and the away team, the mean over all earlier matches of the season
(`_avg`) and over the last three (`_latest_avg`) of `league_points`, `adj_league_points`, `score_for`,
`score_against`, `adj_score_for` and `adj_score_against`, such as `home_league_points_avg`, never including its own
match. Only played matches and the numbers the feed carries SHALL count.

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
- **THEN** a team's second match carries its `score_for` average and a missing `adj_score_for` and
  `adj_league_points` average

#### Scenario: An upcoming match adds no form

- **GIVEN** a team that won its only played match and has two upcoming fixtures
- **WHEN** the source transforms the season with its fixtures
- **THEN** both upcoming matches carry a `league_points` average of 3 and a `score_for` average of that win's goals
