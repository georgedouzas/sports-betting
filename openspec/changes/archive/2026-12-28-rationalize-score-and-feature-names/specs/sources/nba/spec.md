## MODIFIED Requirements

### Requirement: NBA snapshots

`get_data` SHALL return a `preplay` row at time zero for every kept game and a `postplay` row at time zero for
every completed game. The post-play row SHALL carry the final score as `home_score` and `away_score`, the four ESPN
quarters as `home_score_first_quarter` to `home_score_fourth_quarter` and the away twins, and every later period summed
as `home_score_overtime` and `away_score_overtime`, zero when none was played. It MUST NOT carry any market column.

#### Scenario: Completed game

- **WHEN** Boston Celtics beat New York Knicks 120 to 96 at home
- **THEN** the post-play row has `home_score` 120, `away_score` 96 and `home_score_overtime` 0

#### Scenario: Game never played

- **WHEN** a season holds a game that was not completed
- **THEN** that game has only a `preplay` row

#### Scenario: Overtime summed

- **WHEN** a game went to two overtimes, the home team scoring 8 and 10 in them
- **THEN** its post-play `home_score_overtime` is 18

#### Scenario: Two-way markets only

- **WHEN** the source transforms a month of games
- **THEN** no column is named as a market of the market model

### Requirement: NBA form features

The pre-play row SHALL carry, for the home and the away team, the mean over all earlier games of the season (`_avg`)
and over the last three earlier games (`_latest_avg`) of `score_for`, `score_against` and `wins`, named such as
`home_score_for_avg`. A feature MUST never include the result of its own game.

#### Scenario: Form before the game

- **WHEN** Boston Celtics won 120 to 96 and then play at home again
- **THEN** the season's first game has no `home_score_for_avg`, and the later pre-play row has `home_score_for_avg`
  120 and `home_wins_avg` 1
