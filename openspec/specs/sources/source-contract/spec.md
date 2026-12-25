# sources/source-contract Specification

## Purpose

Defines the contract every data source implements: the items it declares, the catalogue it reads, the payloads the
library fetches for it, the long snapshots it returns, and the schemas that validate statistics and odds snapshots.

## Requirements

### Requirement: Source identity

Every source SHALL expose the class attributes `name` and `sport`. `sport` MUST name the one sport of a statistics
source and MUST be `None` for an odds vendor that carries several sports and takes the sport of the source it is paired
with. A source MUST NOT carry a `kind` attribute: its kind is its base class.

#### Scenario: Statistics source identity

- **WHEN** a user reads `name` and `sport` of `FootballDataStats()`
- **THEN** they are `football_data` and `soccer`
- **AND** the source has no `kind` attribute

#### Scenario: Multi-sport odds vendor

- **WHEN** a user reads `sport` of `OddsApi(key_env='ODDS_API_KEY', markets=['h2h'])`
- **THEN** it is `None`

### Requirement: Abstract source contract

A source SHALL implement exactly two methods: `get_items()`, which returns every `Item` the source holds, and
`get_data(items)`, which returns the long snapshots of some of those items. An odds source's `get_items` SHALL take a
`schedule=None`. Instantiating a source class that leaves either method unimplemented MUST raise `TypeError`.

#### Scenario: Base class cannot be instantiated

- **WHEN** a user calls `BaseSource()`
- **THEN** Python raises `TypeError` whose message mentions `abstract`

#### Scenario: Items without a way to get their data

- **WHEN** a user instantiates a `BaseStatsSource` subclass that implements `get_items` only
- **THEN** Python raises `TypeError` whose message mentions `get_data`

### Requirement: Statistics and odds sources are distinguishable

A statistics source SHALL be an instance of `BaseStatsSource` and an odds source SHALL be an instance of
`BaseOddsSource`, so a caller can tell the two kinds apart by type. Every source the library ships MUST derive from
exactly one of the two.

#### Scenario: Odds source is not a statistics source

- **WHEN** a caller checks `isinstance(source, BaseStatsSource)` for a concrete `BaseOddsSource` subclass
- **THEN** the check returns `False`

#### Scenario: Every shipped source has one kind

- **WHEN** a caller checks each concrete source class exported by `sportsbet.sources`
- **THEN** each is a subclass of exactly one of `BaseStatsSource` and `BaseOddsSource`

### Requirement: Schedule need

An odds source SHALL declare the boolean class attribute `needs_schedule`, saying whether it holds items only for the
matches of a schedule. By default it MUST be `False`, for a source that carries its own schedule.

#### Scenario: Source with its own schedule

- **WHEN** a caller reads `needs_schedule` of `FootballDataOdds()`
- **THEN** it is `False`

### Requirement: HTTP errors raise

`download` SHALL raise `aiohttp.ClientResponseError` when a server answers a request with an error status, and MUST NOT
return bytes for an error response. The error SHALL name the URL without its query string, in its message and in any
chained error, so a credential in the query never reaches a traceback or a log.

#### Scenario: Missing remote file

- **WHEN** a caller downloads a URL whose server answers with status 404
- **THEN** `download` raises `aiohttp.ClientResponseError`

#### Scenario: Key kept out of the error

- **GIVEN** a URL whose query holds `apiKey=secret`
- **WHEN** the server answers with status 401
- **THEN** `download` raises `aiohttp.ClientResponseError` with status 401 whose message names the URL without its
  query
- **AND** `secret` appears nowhere in the formatted traceback

### Requirement: Snapshot output

`get_data(items)` SHALL return a long data frame with one row per match and moment, carrying `event_status`,
`event_time`, the kick-off instant `date` in UTC, `league`, `division`, `year`, `home_team` and `away_team`, so that
`date + event_time` is the wall-clock instant of a snapshot. An odds source MUST also carry a `provider` column, one
column per market and the lines of "Odds lines".

#### Scenario: Statistics source builds moments

- **GIVEN** the `MyStats` example source of the `BaseStatsSource` documentation and one played match scored 2 to 1
- **WHEN** a caller gets the data of its items
- **THEN** the event statuses are `preplay` and `postplay`, and the post-play `home_score` is 2

### Requirement: Statistics carry scores, not outcomes

A statistics source MUST carry the running score as `home_score` and `away_score` on its in-play and post-play rows,
and SHALL carry the period scores of "Score columns" on its post-play rows. It MUST NOT carry a column named as a market
of the market model, since the dataloader settles those markets.

#### Scenario: No outcome columns

- **WHEN** the football-data statistics are transformed
- **THEN** no column is named `moneyline_home_regulation`

### Requirement: Score columns

A statistics source SHALL name the score of a period `home_score_<period>` and `away_score_<period>`, with a period
of the market model. It SHALL supply the periods its feed records and no derived period, and it MUST NOT supply a
`game` score where the feed does not say whether overtime was played.

#### Scenario: Quarters, not halves

- **WHEN** a basketball source reads a feed that records the four quarters and the extra periods
- **THEN** its post-play rows carry `home_score_1q` to `home_score_4q` and `home_score_ot`, and no `home_score_1h`

### Requirement: Odds lines

An odds source SHALL quote the line of each line market it prices in a column `total_line_<period>` or
`spread_line_<period>`, on the same row as the prices. A handicap line SHALL be given from the home team's side, so
a home team giving one and a half goals has the line -1.5. A row that prices a line market without its line MUST NOT
occur.

#### Scenario: A totals price carries its line

- **WHEN** a source quotes over 220.5 at 1.91 and under 220.5 at 1.91 for a full basketball game
- **THEN** the row has `total_over_game` 1.91, `total_under_game` 1.91 and `total_line_game` 220.5

### Requirement: Odds format

An odds source SHALL declare the class attribute `odds_format`, one of `decimal`, `american` and `fractional`, with
`decimal` as the default. The dataloader SHALL convert the prices `get_data` returns to decimal before validation, and
leave its lines unchanged. A format outside the vocabulary MUST raise `ValueError` naming it.

#### Scenario: American prices become decimal

- **GIVEN** an odds source with `odds_format = 'american'` whose data prices `moneyline_home_regulation` at -200
- **WHEN** a dataloader extracts its training data
- **THEN** the price is 1.5

### Requirement: Items

An `Item` SHALL be an immutable record of a `url` and its `params`. The `url` is a web URL or a `file://` path and MUST
NOT hold a credential. The `params` MUST name the season the data belongs to, its `league`, `division` and `year`, and
MAY hold more that the source needs to tell its items apart. A caller selects the data of a season by the items whose
`params` name it.

#### Scenario: Season of an item

- **WHEN** a caller builds `Item(url='https://example.com/2025.csv', params={'league': 'England', 'division': 1,
  'year': 2025})`
- **THEN** its `params['year']` is 2025

### Requirement: Downloading

`download(urls)` SHALL return the bytes behind each URL in the order given. A `file://` URL MUST be read from disk.
Every other URL MUST be read over HTTP, concurrently with at most 20 connections, decoded and re-encoded as
ISO-8859-1. A URL given more than once MUST be read once and answered at each place.

#### Scenario: Order kept

- **GIVEN** three files `a`, `b` and `c` on disk holding their own names
- **WHEN** a caller downloads their `file://` URIs in the order `c`, `a`, `b`
- **THEN** it returns `b'c'`, `b'a'` and `b'b'`

#### Scenario: Repeated URL

- **WHEN** a caller downloads the same `file://` URI twice
- **THEN** both places hold its bytes
