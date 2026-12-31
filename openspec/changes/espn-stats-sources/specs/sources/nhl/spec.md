## Purpose

Defines `NHLStatsSource`, the free hockey statistics source that reads the NHL schedule and final scores from ESPN,
updated through a season, and turns them into pre-play and post-play snapshots.

## ADDED Requirements

### Requirement: NHL source identity
`NHLStatsSource` SHALL be a statistics source with the name `nhl` and the sport `ice_hockey`. It publishes the league
`NHL` with the single division 1 and its requests carry no credential.

#### Scenario: Identity
- **WHEN** a user reads `name` and `sport` of `NHLStatsSource()`
- **THEN** they are `nhl` and `ice_hockey`
- **AND** it is a `BaseStatsSource`

### Requirement: NHL catalogue
`get_items` SHALL read the seasons at
`https://sports.core.api.espn.com/v2/sports/hockey/leagues/nhl/seasons?limit=100`, taking the year from the last path
segment of each reference, the year the season ends in. For each season it SHALL give ten items, one per month from
September of the year before to June, each requesting
`https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard` with `dates=<YYYYMM>` and `limit=1000`.

#### Scenario: Season 2026 windows
- **WHEN** a user gets the items of the 2026 season
- **THEN** there are ten, the first requests `202509` and the last `202606`

### Requirement: NHL competition games only
`get_data` SHALL keep regular season and play-off games. It MUST drop pre-season games, which the feed files under
season type 1, and games whose competition the feed labels `ALLSTAR` or `QRR`, the 4 Nations Face-Off.

#### Scenario: A national team tournament dropped
- **WHEN** a month holds a `QRR` game between Sweden and Canada filed under the regular season
- **THEN** neither team appears in the snapshots

### Requirement: NHL snapshots
`get_data` SHALL return a `preplay` row for every kept game and a `postplay` row for every completed game, carrying the
final score as `home_score` and `away_score`, the three ESPN periods as `home_score_first_period` to
`home_score_third_period` and the away twins, every later period summed as `home_score_overtime`, zero when none was
played, and `home_score_shootout` and `away_score_shootout`.

#### Scenario: A game won in overtime
- **WHEN** a game ends 2 to 3 with the away side scoring in the fourth line score and the feed marks it `Final/OT`
- **THEN** the post-play row has `away_score_overtime` 1 and `away_score_shootout` 0

#### Scenario: Two overtimes in a play-off
- **WHEN** a play-off game ends after two overtime periods with the home side scoring in the second
- **THEN** its post-play `home_score_overtime` is 1 and `home_score_shootout` 0

### Requirement: NHL shootout
In a game the feed marks `Final/SO`, the last line score SHALL be read as the shootout, one for the side that wins it
and zero for the other, and the periods between the third and it SHALL be the overtime. A game without a shootout SHALL
carry a shootout score of zero for both sides.

#### Scenario: A game won in a shootout
- **WHEN** the feed reports a `Final/SO` game ending 2 to 3 with line scores 0, 1, 1, 0, 0 at home and 1, 1, 0, 0, 1
  away
- **THEN** its post-play row has `home_score_shootout` 0, `away_score_shootout` 1 and both overtime scores 0

### Requirement: NHL form features
Every row of a game SHALL carry, for the home and the away team, the mean over all earlier played games of the season
(`_avg`) and over the last three earlier played games (`_latest_avg`) of `score_for`, `score_against` and `wins`. A
feature MUST never include the result of its own game.

#### Scenario: Form before the game
- **WHEN** Boston Bruins won 4 to 1 and then play at home again
- **THEN** the later pre-play row has `home_score_for_avg` 4 and `home_wins_avg` 1

### Requirement: Empty NHL payloads
`get_data` SHALL return an empty data frame when no item holds a kept game.

#### Scenario: No payloads
- **WHEN** a caller calls `NHLStatsSource().get_data(items=[])`
- **THEN** it returns an empty data frame
