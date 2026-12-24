# Delta for sources/nba

## MODIFIED Requirements

### Requirement: NBA snapshots

`to_snapshots` SHALL return a `preplay` row at time zero for every kept game and a `postplay` row at time zero for
every completed game. The post-play row SHALL carry the final score as `home_score` and `away_score`, the four quarters
of the ESPN line scores as `home_score_1q` to `home_score_4q` and `away_score_1q` to `away_score_4q`, and every later
period summed as `home_score_ot` and `away_score_ot`, zero when none was played. It MUST NOT carry any market column.

#### Scenario: Completed game

- **WHEN** Boston Celtics beat New York Knicks 120 to 96 at home
- **THEN** the post-play row has `home_score` 120, `away_score` 96 and `home_score_ot` 0

#### Scenario: Game never played

- **WHEN** a season holds a game that was not completed
- **THEN** that game has only a `preplay` row

#### Scenario: Overtime summed

- **WHEN** a game went to two overtimes, the home team scoring 8 and 10 in them
- **THEN** its post-play `home_score_ot` is 18

#### Scenario: Two-way markets only

- **WHEN** the source transforms a month of games
- **THEN** no column is named as a market of the market model
