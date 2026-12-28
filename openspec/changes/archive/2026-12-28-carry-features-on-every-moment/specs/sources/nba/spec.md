## MODIFIED Requirements

### Requirement: NBA form features

Every row of a game SHALL carry, for the home and the away team, the mean over all earlier games of the season
(`_avg`) and over the last three earlier games (`_latest_avg`) of `score_for`, `score_against` and `wins`, named
such as `home_score_for_avg`. A feature MUST never include the result of its own game.

#### Scenario: Form before the game

- **WHEN** Boston Celtics won 120 to 96 and then play at home again
- **THEN** the season's first game has no `home_score_for_avg`, and the later pre-play row has `home_score_for_avg`
  120 and `home_wins_avg` 1

#### Scenario: Form on every moment

- **WHEN** Boston Celtics won 120 to 96 and then play a second completed game at home
- **THEN** the pre-play and post-play rows of the second game both carry `home_score_for_avg` 120
