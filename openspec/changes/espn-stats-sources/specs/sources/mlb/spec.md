## Purpose

Defines `MLBStatsSource`, the free baseball statistics source that reads the MLB schedule and final scores from ESPN,
updated through a season, and turns them into pre-play and post-play snapshots.

## ADDED Requirements

### Requirement: MLB source identity
`MLBStatsSource` SHALL be a statistics source with the name `mlb` and the sport `baseball`. It publishes the league
`MLB` with the single division 1 and its requests carry no credential.

#### Scenario: Identity
- **WHEN** a user reads `name` and `sport` of `MLBStatsSource()`
- **THEN** they are `mlb` and `baseball`
- **AND** it is a `BaseStatsSource`

### Requirement: MLB catalogue
`get_items` SHALL read the seasons at
`https://sports.core.api.espn.com/v2/sports/baseball/leagues/mlb/seasons?limit=100`, taking the year from the last
path segment of each reference, the year the season is played in. For each season it SHALL give nine items, one per
month from March to November, each requesting
`https://site.api.espn.com/apis/site/v2/sports/baseball/mlb/scoreboard` with `dates=<YYYYMM>` and `limit=1000`.

#### Scenario: Season 2025 windows
- **WHEN** a user gets the items of the 2025 season
- **THEN** there are nine, the first requests `202503` and the last `202511`

### Requirement: MLB competition games only
`get_data` SHALL keep regular season and play-off games. It MUST drop spring training games, which the feed files
under season type 1, and games whose competition the feed labels `ALLSTAR`.

#### Scenario: The All-Star game dropped
- **WHEN** a July month holds an `ALLSTAR` game between American All-Stars and National All-Stars
- **THEN** neither team appears in the snapshots

### Requirement: MLB innings
The post-play row of a completed game SHALL carry the first nine ESPN line scores as `home_score_first_inning` to
`home_score_ninth_inning` and the away twins, and every later inning summed as `home_score_overtime` and
`away_score_overtime`, zero when none was played. An inning of the first nine the other side batted and this side did not
SHALL count zero, and an inning neither side batted SHALL be missing.

#### Scenario: The home side does not bat in the ninth
- **WHEN** a completed game ends 10 to 3 with eight home line scores and nine away ones
- **THEN** its post-play `home_score_ninth_inning` is 0 and `home_score_overtime` 0

#### Scenario: Extra innings summed
- **WHEN** a game marked `Final/10` ends 4 to 5 with the away side scoring 1 in the tenth line score
- **THEN** its post-play `away_score_overtime` is 1

#### Scenario: A game called after seven innings
- **WHEN** the feed marks a completed game `Final/7` with seven line scores for each side
- **THEN** its post-play `home_score_eighth_inning` and `home_score_ninth_inning` are missing

### Requirement: MLB team counts
The post-play row of a completed game SHALL carry each team's hits and errors from the ESPN scoreboard as `hits` and
`errors`, both as `home_<statistic>` and `away_<statistic>` and as the count of the whole game, extra innings included,
`home_<statistic>_game` and `away_<statistic>_game`. A count the scoreboard does not give SHALL be missing.

#### Scenario: Hits of a game
- **WHEN** ESPN reports 4 home and 9 away hits for a completed game
- **THEN** its post-play row has `home_hits` 4, `home_hits_game` 4, `away_hits` 9 and `away_hits_game` 9

### Requirement: MLB form features
Every row of a game SHALL carry, for the home and the away team, the mean over all earlier played games of the season
(`_avg`) and over the last three earlier played games (`_latest_avg`) of `score_for`, `score_against` and `wins`. A
feature MUST never include the result of its own game, and a postponed game MUST take no place in the last three.

#### Scenario: A postponed game
- **WHEN** a game the feed marks `Postponed` sits between two played games of a team
- **THEN** it has only a `preplay` row and the team's next `home_score_for_latest_avg` ignores it

### Requirement: Empty MLB payloads
`get_data` SHALL return an empty data frame when no item holds a kept game.

#### Scenario: No payloads
- **WHEN** a caller calls `MLBStatsSource().get_data(items=[])`
- **THEN** it returns an empty data frame
