## MODIFIED Requirements

### Requirement: EuroLeague snapshots

`get_data` SHALL return a `preplay` row at time zero for every game and a `postplay` row at time zero for every
played game. The post-play row SHALL carry the final score as `home_score` and `away_score`, the quarters as
`home_score_first_quarter` to `home_score_fourth_quarter` and the away twins, and the extra periods summed as
`home_score_overtime` and `away_score_overtime`, zero when none were played. It MUST NOT carry any market column.

#### Scenario: Played game

- **WHEN** Alba Berlin lost 77 to 87 at home, scoring 20, 21, 22 and 14 over the quarters
- **THEN** its post-play row has `home_score` 77, `away_score` 87, `home_score_fourth_quarter` 14 and
  `home_score_overtime` 0

#### Scenario: Unplayed game

- **WHEN** the season holds three played games and one unplayed game
- **THEN** the source returns seven rows and the unplayed game has only a `preplay` row

#### Scenario: Two-way markets only

- **WHEN** a dataloader pairs the EuroLeague statistics with odds pricing `moneyline_home_game` and
  `moneyline_away_game`
- **THEN** both markets are settled and no `moneyline_draw_game` target exists

### Requirement: EuroLeague form features

The pre-play row SHALL carry, for the home and the away team, the mean over all earlier games of the season (`_avg`)
and over the last three earlier games (`_latest_avg`) of `score_for`, `score_against` and `wins`, named such as
`home_score_for_avg`. A feature MUST never include the result of its own game.

#### Scenario: Form before the game

- **WHEN** Panathinaikos Athens won 87 to 77 and then plays at home
- **THEN** the first game of the season has no `home_score_for_avg`, and the later pre-play row has
  `home_score_for_avg` 87 and `home_wins_avg` 1
