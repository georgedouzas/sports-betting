## MODIFIED Requirements

### Requirement: EuroLeague form features

Every row of a game SHALL carry, for the home and the away team, the mean over all earlier games of the season
(`_avg`) and over the last three earlier games (`_latest_avg`) of `score_for`, `score_against` and `wins`, named
such as `home_score_for_avg`. A feature MUST never include the result of its own game.

#### Scenario: Form before the game

- **WHEN** Panathinaikos Athens won 87 to 77 and then plays at home
- **THEN** the first game of the season has no `home_score_for_avg`, and the later pre-play row has
  `home_score_for_avg` 87 and `home_wins_avg` 1

#### Scenario: Form on every moment

- **WHEN** Panathinaikos Athens won 87 to 77 and then plays a second completed game at home
- **THEN** the pre-play and post-play rows of the second game both carry `home_score_for_avg` 87
