## MODIFIED Requirements

### Requirement: Football-data form features

The pre-play row SHALL carry, for the home and the away team, the mean over the earlier played matches of the season
(`_avg`) and over the last three of them (`_latest_avg`) of `points`, `adj_points`, `goals_for`, `goals_against`,
`adj_goals_for` and `adj_goals_against`, such as `home_points_avg`, never including its own match. Adjusted goals SHALL
be the goals plus the red cards, a twentieth of the yellow cards, a tenth of the shots on target, a fiftieth of the
shots and a hundredth of the corners, the opponent's for against. A number the feed lacks MUST count as missing.

#### Scenario: First match has no form

- **WHEN** the source transforms a season whose first match is Arsenal at home
- **THEN** that match's `home_points_avg` is missing

#### Scenario: Form from the earlier match

- **WHEN** Chelsea lost its first match and then plays at home
- **THEN** that pre-play `home_points_avg` is 0

#### Scenario: Adjusted goals count each statistic once

- **GIVEN** a team that in its first match scored 2 goals with 1 red card, 2 yellow cards, 5 shots on target, 10 shots
  and 4 corners
- **WHEN** the source transforms the season
- **THEN** the `adj_goals_for` average that team carries into its second match is 3.84

#### Scenario: A season without match statistics

- **GIVEN** a season file with goals but no shots, shots on target, corners or cards
- **WHEN** the source transforms the season
- **THEN** a team's second match carries its `goals_for` average and a missing `adj_goals_for` and `adj_points` average

#### Scenario: An upcoming match adds no form

- **GIVEN** a team that won its only played match and has two upcoming fixtures
- **WHEN** the source transforms the season with its fixtures
- **THEN** both upcoming matches carry a `points` average of 3 and a `goals_for` average of that win's goals
