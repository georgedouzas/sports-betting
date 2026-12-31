# Spec Delta

## ADDED Requirements

### Requirement: NBA team counts

The post-play row of a completed game SHALL carry each team's rebounds, assists and three-pointers made from the ESPN
scoreboard as `rebounds`, `assists` and `three_pointers`, both as the running count `home_<statistic>` and
`away_<statistic>` and as the count of the whole game, overtime included, `home_<statistic>_game` and
`away_<statistic>_game`. A count the scoreboard does not give SHALL be missing.

#### Scenario: Rebounds of a game

- **WHEN** ESPN reports 45 home and 38 away rebounds for a completed game
- **THEN** its post-play row has `home_rebounds` 45, `home_rebounds_game` 45, `away_rebounds` 38 and
  `away_rebounds_game` 38

#### Scenario: A game without team statistics

- **WHEN** ESPN reports a completed game with no team statistics
- **THEN** its post-play row has missing rebounds, assists and three-pointers
