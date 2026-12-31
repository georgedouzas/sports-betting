# sources/nba Specification

## Purpose

Defines `NBAStatsSource`, the free basketball statistics source that reads the NBA schedule and final scores from ESPN,
updated through a season, and turns them into pre-play and post-play snapshots with two-way markets.

## Requirements

### Requirement: NBA source identity

`NBAStatsSource` SHALL be a statistics source with the name `nba` and the sport `basketball`. It publishes the league `NBA`
with the single division 1 and its requests carry no credential.

#### Scenario: Identity

- **WHEN** a user reads `name` and `sport` of `NBAStatsSource()`
- **THEN** they are `nba` and `basketball`
- **AND** it is a `BaseStatsSource`

### Requirement: NBA catalogue

`get_items` SHALL read the seasons at
`https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/seasons?limit=100`, one per season reference the
feed lists, taking the year from the last path segment of the reference without conversion, since the feed already
names a season by the year it ends in. The items are sorted by year.

#### Scenario: Seasons from the feed

- **WHEN** the feed lists the season references ending in `/2026`, `/2025` and `/2024`
- **THEN** the items belong to the `NBA` division 1 seasons 2024, 2025 and 2026 in that order

### Requirement: One request per month

`get_items` SHALL give, for each season, eleven items, one per calendar month from September of the year before
`year` to July of `year`, each with `params` naming the season. Each item MUST request the ESPN scoreboard at
`https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard` with `dates=<YYYYMM>` of the month and
`limit=1000`.

#### Scenario: Season 2026 windows

- **WHEN** a user gets the items of the 2026 season
- **THEN** there are eleven, the first requests `202509` and the last `202607`

### Requirement: Competition games only

`get_data` SHALL keep regular season and play-off games. It MUST drop pre-season games, which the feed files under
season type 1, and exhibition games whose competition the feed labels `ALLSTAR`.

#### Scenario: All-star game dropped

- **WHEN** a month holds all-star games between `Team Stripes`, `Team Stars` and `World`, filed under the regular
  season
- **THEN** none of those teams appears in the snapshots

#### Scenario: Pre-season dropped

- **WHEN** a month holds a pre-season game between Philadelphia 76ers and Brooklyn Nets
- **THEN** neither team appears in the snapshots

#### Scenario: Play-off kept

- **WHEN** a month holds a play-off game of Los Angeles Lakers against New York Knicks
- **THEN** the game has a `preplay` and a `postplay` row

### Requirement: NBA games

`get_data` SHALL read each kept event with the `home` and `away` competitors' display names as teams, the event
`date` as the tip-off in UTC, and the score only when the competition status is completed. An event without a home or
away competitor or without a date MUST be skipped. Months of the same season MUST be combined and sorted by date
before the form is computed.

#### Scenario: Tip-off in UTC

- **WHEN** the feed dates a Boston Celtics home game `2025-10-21T23:30Z`
- **THEN** its `date` is `2025-10-21 23:30` UTC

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

Every row of a game SHALL carry, for the home and the away team, the mean over all earlier played games of the season
(`_avg`) and over the last three earlier played games (`_latest_avg`) of `score_for`, `score_against` and `wins`,
named such as `home_score_for_avg`. A feature MUST never include the result of its own game, and a game that was not
played MUST take no place in the last three.

#### Scenario: Form before the game

- **WHEN** Boston Celtics won 120 to 96 and then play at home again
- **THEN** the season's first game has no `home_score_for_avg`, and the later pre-play row has `home_score_for_avg`
  120 and `home_wins_avg` 1

#### Scenario: Form on every moment

- **WHEN** Boston Celtics won 120 to 96 and then play a second completed game at home
- **THEN** the pre-play and post-play rows of the second game both carry `home_score_for_avg` 120

#### Scenario: A postponed game takes no place in the last three

- **GIVEN** a team that scored 100, 110 and 120 in its three played games, with a postponed game between the second and
  the third
- **WHEN** the source transforms the season
- **THEN** its next home game carries a `home_score_for_latest_avg` of 110

### Requirement: Empty NBA payloads

`get_data` SHALL return an empty data frame when no item holds a kept game.

#### Scenario: No payloads

- **WHEN** a caller calls `NBAStatsSource().get_data(items=[])`
- **THEN** it returns an empty data frame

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
