## MODIFIED Requirements

### Requirement: NBA form features

Every row of a game SHALL carry, for the home and the away team, the mean over all earlier played games of the season
(`_avg`) and over the last three earlier played games (`_latest_avg`) of `score_for`, `score_against` and `wins`,
named such as `home_score_for_avg`. A feature MUST never include the result of its own game, and a game that was not
played MUST take no place in the last three.

#### Scenario: Form before the game

- **WHEN** Boston Celtics won 120 to 96 and then play at home again
- **THEN** the season's first game has no `home_score_for_avg`, and the later pre-play row has `home_score_for_avg`
  120 and `home_wins_avg` 1

#### Scenario: Form on every moment

- **WHEN** Boston Celtics won 120 to 96 and then play a second completed game at home
- **THEN** the pre-play and post-play rows of the second game both carry `home_score_for_avg` 120

#### Scenario: A postponed game takes no place in the last three

- **GIVEN** a team that scored 100, 110 and 120 in its three played games, with a postponed game between the second and
  the third
- **WHEN** the source transforms the season
- **THEN** its next home game carries a `home_score_for_latest_avg` of 110

### Requirement: NBA games

`get_data` SHALL read each kept event with the `home` and `away` competitors' display names as teams, the event
`date` as the tip-off in UTC, and the score only when the competition status is completed. An event without a home or
away competitor or without a date MUST be skipped. Months of the same season MUST be combined and sorted by date
before the form is computed.

#### Scenario: Tip-off in UTC

- **WHEN** the feed dates a Boston Celtics home game `2025-10-21T23:30Z`
- **THEN** its `date` is `2025-10-21 23:30` UTC
