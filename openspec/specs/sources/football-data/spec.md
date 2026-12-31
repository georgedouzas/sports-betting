# sources/football-data Specification

## Purpose

Defines `FootballDataStatsSource` and `FootballDataOddsSource`, the free soccer statistics and odds sources read from the
football-data.co.uk feed, which publishes the schedule, results, match statistics and bookmaker prices in one file.

## Requirements

### Requirement: Football-data source identity

`FootballDataStatsSource` and `FootballDataOddsSource` SHALL share the name `football_data` and the sport `soccer`, one a
statistics and the other an odds source by their base class. They read the same files and need no credential.

#### Scenario: Statistics identity

- **WHEN** a user reads `name` and `sport` of `FootballDataStatsSource()`
- **THEN** they are `football_data` and `soccer`
- **AND** it is a `BaseStatsSource` and not a `BaseOddsSource`

#### Scenario: Shared files declared once

- **WHEN** a caller gets the items of `FootballDataStatsSource()` and of `FootballDataOddsSource()` from the same feed
- **THEN** the two lists are equal

### Requirement: Covered leagues

The sources SHALL cover England, Scotland, Germany, Italy, Spain, France, Netherlands, Belgium, Portugal, Turkey and
Greece through one index page each at `https://www.football-data.co.uk/<league in lower case>m.php`. They SHALL cover
Argentina, Austria, Brazil, China, Denmark, Finland, Ireland, Japan, Mexico, Norway, Poland, Romania, Russia, Sweden,
Switzerland and USA through one whole-history file each at `https://www.football-data.co.uk/new/<code>.csv`.

#### Scenario: Index page of a league

- **WHEN** a user gets the items of `FootballDataStatsSource()`
- **THEN** the source reads `https://www.football-data.co.uk/italym.php`

#### Scenario: Whole-history league

- **WHEN** a user gets the items of `FootballDataStatsSource()`
- **THEN** the source reads `https://www.football-data.co.uk/new/BRA.csv`

### Requirement: Football-data catalogue

The `params` of the items SHALL give, sorted, the league, division and year of every season file an index page links
to and of every season a whole-history file holds. A season is named by the year it ends in. A two-digit season year at
or below 68 MUST map to the 2000s and above 68 to the 1900s. Feed division `0` to `3` of England and Scotland MUST map
to divisions 1 to 4, `C` to division 5, and other leagues keep their digit.

#### Scenario: Season file of the Premier League

- **WHEN** an England index page links to `mmz4281/2425/E0.csv`
- **THEN** an item has the `params` `{'league': 'England', 'division': 1, 'year': 2025}`

### Requirement: Kick-off instant

The sources SHALL set `date` to the kick-off instant as a UTC timestamp, read from the feed's `Date` and `Time` in UK
time (`Europe/London`). A match without a `Time` MUST start at midnight UK time.

#### Scenario: Summer kick-off

- **WHEN** the feed lists a match on 10/08/2024 at 20:00
- **THEN** its `date` is `2024-08-10 19:00` UTC

#### Scenario: Winter kick-off

- **WHEN** the feed lists a match on 26/12/2024 at 15:00
- **THEN** its `date` is `2024-12-26 15:00` UTC

### Requirement: Football-data statistics moments

`FootballDataStatsSource.get_data` SHALL return for each played match a `preplay` row at time zero, an `inplay` row at
45 minutes with the half-time score when the feed has it, and a `postplay` row at time zero with the full-time score.
The in-play and post-play rows MUST carry the running score as `home_score` and `away_score`. The feed's matches are
league matches with no extra time, so the full-time score is the whole match.

#### Scenario: Every moment

- **WHEN** the source gets the data of a season of four played matches with half-time scores
- **THEN** it returns twelve rows with the statuses `preplay`, `inplay` and `postplay`, and the in-play time is 45

#### Scenario: Half-time goals

- **WHEN** a match was 0 to 2 at half time and 1 to 3 at full time
- **THEN** its in-play `home_score` is 0 and its post-play `home_score` is 1

#### Scenario: Wall-clock address

- **WHEN** a match kicks off at `2024-08-10 19:00`
- **THEN** its in-play `date` plus its `event_time` in minutes is `2024-08-10 19:45`

### Requirement: Football-data form features

Every row of a match SHALL carry, for the home and the away team, the mean over all earlier matches of the season
(`_avg`) and over the last three earlier played matches (`_latest_avg`) of `league_points`, `adj_league_points`,
`score_for`, `score_against`, `adj_score_for` and `adj_score_against`, such as `home_league_points_avg`, never
including its own match. Only played matches and the numbers the feed carries SHALL count.

#### Scenario: First match has no form

- **WHEN** the source transforms a season whose first match is Arsenal at home
- **THEN** that match's `home_league_points_avg` is missing

#### Scenario: Form from the earlier match

- **WHEN** Chelsea lost its first match and then plays at home
- **THEN** that pre-play `home_league_points_avg` is 0

#### Scenario: Form on every moment

- **WHEN** Chelsea lost its first match and then plays at home
- **THEN** the `preplay`, `inplay` and `postplay` rows of that match all carry `home_league_points_avg` 0

#### Scenario: Adjusted goals count each statistic once

- **GIVEN** a team that in its first match scored 2 goals with 1 red card, 2 yellow cards, 5 shots on target, 10 shots
  and 4 corners
- **WHEN** the source transforms the season
- **THEN** the `adj_score_for` average that team carries into its second match is 3.84

#### Scenario: A season without match statistics

- **GIVEN** a season file with goals but no shots, shots on target, corners or cards
- **WHEN** the source transforms the season
- **THEN** a team's second match carries its `score_for` average

#### Scenario: An upcoming match adds no form

- **GIVEN** a team that won its only played match and has two upcoming fixtures
- **WHEN** the source transforms the season with its fixtures
- **THEN** both upcoming matches carry a `league_points` average of 3 and a `score_for` average of that win's goals

#### Scenario: The last three played matches

- **GIVEN** a team that scored 1, 2 and 3 goals in its three played matches and has two upcoming fixtures
- **WHEN** the source transforms the season with its fixtures
- **THEN** both upcoming matches carry a `score_for_latest_avg` of 2

### Requirement: Football-data odds snapshots

`FootballDataOddsSource.get_data` SHALL return one `preplay` row at time zero per match and provider, for the providers
`market_average` and `market_maximum`, with the prices of the three regulation moneyline markets,
`total_over_regulation` and `total_under_regulation`, and `total_line_regulation` 2.5. A price column the feed lacks or
leaves empty MUST be filled from its closing price column.

#### Scenario: Providers exploded

- **WHEN** the source gets the data of a season with average and maximum prices
- **THEN** the providers are `market_average` and `market_maximum`, every status is `preplay`, and Arsenal's average
  `moneyline_home_regulation` is 1.80

#### Scenario: Closing price fills the gap

- **WHEN** the feed carries only the closing average columns `AvgCH`, `AvgCD` and `AvgCA`
- **THEN** Arsenal's `market_average` `moneyline_home_regulation` is 1.80

### Requirement: Football-data upcoming matches

When the items include the fixtures file, the sources SHALL add the fixtures dated today or later to the season of their
league and division the fixtures item belongs to. An upcoming match MUST get only a `preplay` statistics row, with form
features from the season's played matches, and only `preplay` odds rows. A season whose file is not among the items
SHALL count as one with no played matches, and only the seasons the fixtures items name SHALL get upcoming matches.

#### Scenario: Fixture has no result

- **WHEN** the fixtures file lists a match of the England first division dated after today
- **THEN** the statistics hold a `preplay` row for it and no `inplay` or `postplay` row

#### Scenario: Fixtures without their season file

- **GIVEN** the fixtures item of the England first division alone, and a fixtures file listing upcoming matches of
  England and Spain
- **WHEN** a caller gets the data of that item
- **THEN** the statistics hold one `preplay` row per upcoming England match, with no form
- **AND** they hold no row of Spain

### Requirement: Unplayed season matches

A match of a season file without a full-time score SHALL get only a `preplay` statistics row, and no `inplay` row
without a half-time score.

#### Scenario: Postponed match

- **WHEN** a season file lists a match with empty goal columns
- **THEN** the statistics hold only a `preplay` row for it

### Requirement: Football-data Asian handicap

The Asian handicap prices of a provider SHALL become `spread_home_regulation` and `spread_away_regulation`, with the
feed's home handicap size as `spread_line_regulation`. A match without a handicap size SHALL have no spread prices.

#### Scenario: Asian handicap with its line

- **WHEN** the feed prices a match with `AHh` -0.5, `AvgAHH` 1.95 and `AvgAHA` 1.92
- **THEN** its `market_average` row has `spread_line_regulation` -0.5, `spread_home_regulation` 1.95 and
  `spread_away_regulation` 1.92

### Requirement: Football-data items

`get_items()` SHALL read the feed's index pages and whole-history files and return one item per season the feed
publishes, at its season file, with `params` naming its `league`, `division` and `year`. A whole-history league MUST
give one item per season it covers, all at its one file. The latest season of each league and division MUST also hold
an item at the feed's fixtures file, `https://www.football-data.co.uk/fixtures.csv`.

#### Scenario: Season from the index page

- **GIVEN** an England index page linking to `mmz4281/2425/E0.csv`
- **WHEN** a caller gets the items
- **THEN** one item is at `https://www.football-data.co.uk/mmz4281/2425/E0.csv` with the England first division of 2025

#### Scenario: Whole-history league

- **GIVEN** a Brazil whole-history file covering the 2023 and 2024 seasons
- **WHEN** a caller gets the items
- **THEN** the Brazil season items are of 2023 and 2024, both at that file

#### Scenario: Fixtures of the latest season

- **WHEN** a caller gets the items of that feed
- **THEN** the fixtures file is an item of the Brazil 2024 season and not of 2023

### Requirement: Football-data adjusted scores

The adjusted score of a team in a match SHALL be its goals, plus its red cards, a twentieth of its yellow cards, a
tenth of its shots on target, a fiftieth of its shots and a hundredth of its corners. Its adjusted score against SHALL
be the same sum over the opponent's numbers, and its adjusted league points SHALL compare the two with a draw margin of
a quarter goal.

#### Scenario: A quarter-goal margin is a draw

- **GIVEN** a match whose adjusted scores are 1.2 for and 1.0 against
- **WHEN** the source transforms the season
- **THEN** the team's `adj_league_points` for that match count as a draw, 1

### Requirement: Football-data regulation score

The post-play row of a football-data match SHALL carry `home_score_regulation` and `away_score_regulation` from the
full-time goals, and MUST NOT carry a first-half score.

#### Scenario: Regulation on the post-play row

- **WHEN** a match was 0 to 2 at half time and 1 to 3 at full time
- **THEN** its post-play `home_score_regulation` is 1 and it has no `home_score_first_half`

### Requirement: Football-data missing prices

A price of 1 or less in the feed SHALL be missing in the odds snapshots, since the feed writes 0 for a price it does
not have and a decimal price is always above 1.

#### Scenario: A zero price is missing

- **GIVEN** a feed row whose `AvgAHA` is 0 and whose `AvgAHH` is 1.95 with a handicap of -0.5
- **WHEN** a caller reads the `market_average` odds
- **THEN** `spread_away_regulation` is missing and `spread_home_regulation` is 1.95

### Requirement: Football-data adjusted features only where they exist

A season in which no match has an adjusted score SHALL carry no `adj_` form feature. A selection that mixes it with a
season that has them SHALL keep the `adj_` columns, missing on the rows of the season without them.

#### Scenario: A season without match statistics has no adjusted features

- **GIVEN** a season file with goals but no shots, shots on target, corners or cards
- **WHEN** the source transforms the season
- **THEN** the snapshots have no `adj_` feature column

#### Scenario: Mixed seasons keep the adjusted features where they exist

- **GIVEN** one season file with shots, shots on target, corners and cards, and one with goals alone
- **WHEN** the source transforms both seasons
- **THEN** the snapshots carry `home_adj_score_for_avg`, missing on every row of the season with goals alone

### Requirement: Football-data markets only where they are priced

The odds of a season SHALL carry a market column only when some match of the season prices it, and a line column only
when it carries a market the line settles.

#### Scenario: A season priced on the moneyline alone

- **GIVEN** a season file with moneyline prices and no total or spread prices
- **WHEN** the odds source gets the data of the season
- **THEN** the odds carry the three moneyline markets and no total or spread market or line column

### Requirement: Football-data counts

`FootballDataStatsSource.get_data` SHALL carry on each post-play row the counts the feed records for both teams,
`corners`, `shots`, `shots_on_target`, `fouls`, `yellow_cards` and `red_cards`, as the running count
`home_<statistic>` and `away_<statistic>` and as the regulation count `home_<statistic>_regulation` and
`away_<statistic>_regulation`. A statistic a season's feed does not record SHALL be absent from that season, and a
match the feed leaves without it SHALL be missing.

#### Scenario: Corners of a match

- **WHEN** the feed records 6 home and 5 away corners for a played match
- **THEN** its post-play row has `home_corners` 6, `home_corners_regulation` 6, `away_corners` 5 and
  `away_corners_regulation` 5

#### Scenario: A season without counts

- **WHEN** a season's feed records the goals and no corners
- **THEN** its rows carry no corners column
