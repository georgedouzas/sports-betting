## MODIFIED Requirements

### Requirement: EuroLeague form features

Every row of a game SHALL carry, for the home and the away team, the mean over all earlier played games of the season
(`_avg`) and over the last three earlier played games (`_latest_avg`) of `score_for`, `score_against` and `wins`,
named such as `home_score_for_avg`. A feature MUST never include the result of its own game, and a game that was not
played MUST take no place in the last three.

#### Scenario: Form before the game

- **WHEN** Panathinaikos Athens won 87 to 77 and then plays at home
- **THEN** the first game of the season has no `home_score_for_avg`, and the later pre-play row has
  `home_score_for_avg` 87 and `home_wins_avg` 1

#### Scenario: Form on every moment

- **WHEN** Panathinaikos Athens won 87 to 77 and then plays a second completed game at home
- **THEN** the pre-play and post-play rows of the second game both carry `home_score_for_avg` 87

#### Scenario: A postponed game takes no place in the last three

- **GIVEN** a team that scored 100, 110 and 120 in its three played games, with a postponed game between the second and
  the third
- **WHEN** the source transforms the season
- **THEN** its next home game carries a `home_score_for_latest_avg` of 110

### Requirement: EuroLeague source identity

`EuroLeagueStatsSource` SHALL be a statistics source with the name `euro_league` and the sport `basketball`. It publishes
the league `EuroLeague` with the single division 1 and its requests carry no credential.

#### Scenario: Identity

- **WHEN** a user reads `name` and `sport` of `EuroLeagueStatsSource()`
- **THEN** they are `euro_league` and `basketball`
- **AND** it is a `BaseStatsSource`

### Requirement: EuroLeague catalogue

`get_items` SHALL read the seasons at `https://api-live.euroleague.net/v2/competitions/E/seasons`, one per season the
API lists, named by the year the season ends in, which is the API's season year plus one, sorted by year.

#### Scenario: Seasons from the API

- **WHEN** the API lists the seasons `E2024` with year 2024 and `E2023` with year 2023
- **THEN** the items' `params` are `[{'league': 'EuroLeague', 'division': 1, 'year': 2024}, {'league': 'EuroLeague',
  'division': 1, 'year': 2025}]`

### Requirement: EuroLeague games

`get_data` SHALL read each game of an item with the `local` club as the home team, the `road` club as the away
team, and `date` as the API's `utcDate` in UTC. The score MUST be used only when the game is flagged `played`. A game
without both club names or without `utcDate` MUST be skipped.

#### Scenario: Tip-off in UTC

- **WHEN** the API gives a game in Istanbul the `utcDate` `2024-10-03T16:30:00Z`
- **THEN** its `date` is `2024-10-03 16:30` UTC
