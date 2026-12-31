## Purpose

Defines `NFLStatsSource`, the free American football statistics source that reads the NFL schedule and final scores
from ESPN, updated through a season, and turns them into pre-play and post-play snapshots.

## ADDED Requirements

### Requirement: NFL source identity
`NFLStatsSource` SHALL be a statistics source with the name `nfl` and the sport `american_football`. It publishes the
league `NFL` with the single division 1 and its requests carry no credential.

#### Scenario: Identity
- **WHEN** a user reads `name` and `sport` of `NFLStatsSource()`
- **THEN** they are `nfl` and `american_football`
- **AND** it is a `BaseStatsSource`

### Requirement: NFL catalogue
`get_items` SHALL read the seasons at
`https://sports.core.api.espn.com/v2/sports/football/leagues/nfl/seasons?limit=100`, taking the year from the last
path segment of each reference, the year the season starts in. For each season it SHALL give seven items, one per month
from August of the year to February of the next, each requesting
`https://site.api.espn.com/apis/site/v2/sports/football/nfl/scoreboard` with `dates=<YYYYMM>` and `limit=1000`.

#### Scenario: Season 2025 windows
- **WHEN** a user gets the items of the 2025 season
- **THEN** there are seven, the first requests `202508` and the last `202602`

### Requirement: NFL competition games only
`get_data` SHALL keep regular season and play-off games, the Super Bowl included. It MUST drop pre-season games, which
the feed files under season type 1, and games whose competition the feed labels `ALLSTAR`, the Pro Bowl.

#### Scenario: The Pro Bowl dropped
- **WHEN** a February month holds an `ALLSTAR` game between NFC and AFC and the Super Bowl
- **THEN** only the Super Bowl appears in the snapshots

### Requirement: NFL snapshots
`get_data` SHALL return a `preplay` row for every kept game and a `postplay` row for every completed game, carrying the
final score as `home_score` and `away_score`, the four ESPN quarters as `home_score_first_quarter` to
`home_score_fourth_quarter` and the away twins, and every later period summed as `home_score_overtime` and
`away_score_overtime`, zero when none was played. A game level after overtime SHALL keep its level score.

#### Scenario: A game won in overtime
- **WHEN** a game ends 38 to 44 with the away side scoring 6 in the fifth line score
- **THEN** the post-play row has `away_score_overtime` 6 and `home_score_overtime` 0

### Requirement: NFL form features
Every row of a game SHALL carry, for the home and the away team, the mean over all earlier played games of the season
(`_avg`) and over the last three earlier played games (`_latest_avg`) of `score_for`, `score_against` and `wins`, a
tie counting as no win. A feature MUST never include the result of its own game.

#### Scenario: A tie is not a win
- **WHEN** a team ties its first game 20 to 20 and then plays at home
- **THEN** the later pre-play row has `home_wins_avg` 0

### Requirement: Empty NFL payloads
`get_data` SHALL return an empty data frame when no item holds a kept game.

#### Scenario: No payloads
- **WHEN** a caller calls `NFLStatsSource().get_data(items=[])`
- **THEN** it returns an empty data frame
