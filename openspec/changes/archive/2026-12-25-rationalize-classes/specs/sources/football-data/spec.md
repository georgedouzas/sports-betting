# Delta for sources/football-data

## MODIFIED Requirements

### Requirement: Football-data source identity

`FootballDataStats` and `FootballDataOdds` SHALL share the name `football_data` and the sport `soccer`, one a
statistics and the other an odds source by their base class. They read the same files and need no credential.

#### Scenario: Statistics identity

- **WHEN** a user reads `name` and `sport` of `FootballDataStats()`
- **THEN** they are `football_data` and `soccer`
- **AND** it is a `BaseStatsSource` and not a `BaseOddsSource`

#### Scenario: Shared files declared once

- **WHEN** a caller gets the items of `FootballDataStats()` and of `FootballDataOdds()` from the same feed
- **THEN** the two lists are equal

### Requirement: Football-data statistics moments

`FootballDataStats.get_data` SHALL return for each played match a `preplay` row at time zero with form features,
an `inplay` row at 45 minutes with the half-time score when the feed has it, and a `postplay` row at time zero with
the full-time score. The in-play and post-play rows MUST carry the running score as `home_score` and `away_score`.
`event_time` is given in minutes.

#### Scenario: Every moment

- **WHEN** the source gets the data of a season of four played matches with half-time scores
- **THEN** it returns twelve rows with the statuses `preplay`, `inplay` and `postplay`, and the in-play time is 45

#### Scenario: Half-time goals

- **WHEN** a match was 0 to 2 at half time and 1 to 3 at full time
- **THEN** its in-play `home_score` is 0 and its post-play `home_score` is 1

#### Scenario: Wall-clock address

- **WHEN** a match kicks off at `2024-08-10 19:00`
- **THEN** its in-play `date` plus its `event_time` in minutes is `2024-08-10 19:45`

### Requirement: Football-data odds snapshots

`FootballDataOdds.get_data` SHALL return one `preplay` row at time zero per match and provider, for the providers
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

### Requirement: Covered leagues

The sources SHALL cover England, Scotland, Germany, Italy, Spain, France, Netherlands, Belgium, Portugal, Turkey and
Greece through one index page each at `https://www.football-data.co.uk/<league in lower case>m.php`. They SHALL cover
Argentina, Austria, Brazil, China, Denmark, Finland, Ireland, Japan, Mexico, Norway, Poland, Romania, Russia, Sweden,
Switzerland and USA through one whole-history file each at `https://www.football-data.co.uk/new/<code>.csv`.

#### Scenario: Index page of a league

- **WHEN** a user gets the items of `FootballDataStats()`
- **THEN** the source reads `https://www.football-data.co.uk/italym.php`

#### Scenario: Whole-history league

- **WHEN** a user gets the items of `FootballDataStats()`
- **THEN** the source reads `https://www.football-data.co.uk/new/BRA.csv`

### Requirement: Football-data catalogue

The `params` of the items SHALL give, sorted, the league, division and year of every season file an index page links
to and of every season a whole-history file holds. A season is named by the year it ends in. A two-digit season year at
or below 68 MUST map to the 2000s and above 68 to the 1900s. Feed division `0` to `3` of England and Scotland MUST map
to divisions 1 to 4, `C` to division 5, and other leagues keep their digit.

#### Scenario: Season file of the Premier League

- **WHEN** an England index page links to `mmz4281/2425/E0.csv`
- **THEN** an item has the `params` `{'league': 'England', 'division': 1, 'year': 2025}`

### Requirement: Football-data upcoming matches

When the items include the fixtures file, the sources SHALL add the fixtures dated today or later to the season of their
league and division the fixtures item belongs to. An upcoming match MUST get only a `preplay` statistics row, with form
features from the season's played matches, and only `preplay` odds rows.

#### Scenario: Fixture has no result

- **WHEN** the fixtures file lists a match of the England first division dated after today
- **THEN** the statistics hold a `preplay` row for it and no `inplay` or `postplay` row

## ADDED Requirements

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

## REMOVED Requirements

### Requirement: Index items follow the selection

**Reason**: A source holds all its items and the caller selects among them, so nothing is read for a selection.

**Migration**: Call `get_items()` and keep the items whose `params` are the seasons wanted.

### Requirement: Football-data required items

**Reason**: The season files are items of their own, each naming its season, so no declaration follows a catalogue
read earlier.

**Migration**: Call `get_items()` and keep the items whose `params` are the seasons wanted.

### Requirement: Football-data fixtures items

**Reason**: The fixtures file is an item of each league's latest season, picked with that season.

**Migration**: Select the season in progress, which brings its fixtures item with it.
