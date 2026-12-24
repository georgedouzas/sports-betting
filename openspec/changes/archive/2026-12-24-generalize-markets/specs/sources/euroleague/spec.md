# Delta for sources/euroleague

## MODIFIED Requirements

### Requirement: EuroLeague snapshots

`to_snapshots` SHALL return a `preplay` row at time zero for every game and a `postplay` row at time zero for every
played game. The post-play row SHALL carry the final score as `home_score` and `away_score`, the quarters as
`home_score_1q` to `home_score_4q` and `away_score_1q` to `away_score_4q`, and the extra periods summed as
`home_score_ot` and `away_score_ot`, zero when none were played. It MUST NOT carry any market column.

#### Scenario: Played game

- **WHEN** Alba Berlin lost 77 to 87 at home, scoring 20, 21, 22 and 14 over the quarters
- **THEN** its post-play row has `home_score` 77, `away_score` 87, `home_score_4q` 14 and `home_score_ot` 0

#### Scenario: Unplayed game

- **WHEN** the season holds three played games and one unplayed game
- **THEN** the source returns seven rows and the unplayed game has only a `preplay` row

#### Scenario: Two-way markets only

- **WHEN** a dataloader pairs the EuroLeague statistics with odds pricing `moneyline_home_game` and
  `moneyline_away_game`
- **THEN** both markets are settled and no `moneyline_draw_game` target exists
