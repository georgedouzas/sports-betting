# sources/source-contract Specification

## Purpose

Defines the contract every data source implements: the items it declares, the catalogue it reads, the payloads the
library fetches for it, the long snapshots it returns, and the schemas that validate statistics and odds snapshots.

## Requirements

### Requirement: Source identity

Every source SHALL expose the class attributes `name`, `kind` and `sport`. `kind` MUST be `stats` for a subclass of
`BaseStatsSource` and `odds` for a subclass of `BaseOddsSource`. `sport` MUST name the one sport of a statistics source
and MUST be `None` for an odds vendor that carries several sports and takes the sport of the source it is paired with.

#### Scenario: Statistics source identity

- **WHEN** a user reads `name`, `kind` and `sport` of `FootballDataStats()`
- **THEN** they are `football_data`, `stats` and `soccer`

#### Scenario: Multi-sport odds vendor

- **WHEN** a user reads `sport` of `OddsApi(key_env='ODDS_API_KEY', markets=['h2h'])`
- **THEN** it is `None`

### Requirement: Abstract source contract

A source SHALL implement `list_index_items`, `read_catalogue`, `list_required_items` and `to_snapshots`. Instantiating
a source class that leaves any of these methods unimplemented MUST raise `TypeError`.

#### Scenario: Base class cannot be instantiated

- **WHEN** a user calls `BaseSource()`
- **THEN** Python raises `TypeError` whose message mentions `abstract`

### Requirement: Statistics and odds sources are distinguishable

A statistics source SHALL be an instance of `BaseStatsSource` and an odds source SHALL be an instance of
`BaseOddsSource`, so a caller can tell the two kinds apart by type.

#### Scenario: Odds source is not a statistics source

- **WHEN** a caller checks `isinstance(source, BaseStatsSource)` for a concrete `BaseOddsSource` subclass
- **THEN** the check returns `False`

### Requirement: Catalogue discovery

`list_index_items(selection=None)` SHALL return the `RawItem` objects whose payloads describe what the source
publishes, where `selection` is a parameter grid or `None` for everything. `read_catalogue(payloads)` SHALL turn the
payloads of those items into a list of dictionaries with the keys `league`, `division` and `year`.

#### Scenario: Catalogue from index payloads

- **GIVEN** a source whose `read_catalogue` returns the England and Spain first divisions of 2024
- **WHEN** a caller passes it the payloads of its index items
- **THEN** it returns `[{'league': 'England', 'division': 1, 'year': 2024}, {'league': 'Spain', 'division': 1,
  'year': 2024}]`

### Requirement: Available parameters

`list_available_params()` SHALL fetch the source's index items through `fetch_payloads` with the source's
`request_url`, and return what `read_catalogue` makes of the payloads. It is an instance method because a configured
source, such as one with a key, publishes according to its configuration.

#### Scenario: Bundled catalogue read without the network

- **WHEN** a user calls `SampleSoccerStats().list_available_params()`
- **THEN** it returns `[{'division': 1, 'league': 'England', 'year': 2024}, {'division': 1, 'league': 'Spain',
  'year': 2024}]`

### Requirement: Required items

`list_required_items(params, schedule=None)` SHALL return the `RawItem` objects the selected parameter combinations
need. The result MUST be the same list in the same order for the same parameters. `schedule` carries the matches and
their kick-off instants for an odds source that prices by timestamp, and is `None` otherwise.

#### Scenario: Deterministic declaration

- **WHEN** a caller calls `list_required_items` twice with the same parameter list
- **THEN** the two results are equal

### Requirement: Fixtures items

`list_fixtures_items(params, schedule=None)` SHALL return the items whose payloads yield the upcoming matches. By
default it MUST return the same items as `list_required_items(params, schedule)`. A source whose upcoming matches live
in another file overrides it.

#### Scenario: Default fixtures items

- **WHEN** a caller calls `list_fixtures_items` on `SampleSoccerStats` with the England 2024 combination
- **THEN** it returns the same items as `list_required_items` with that combination

### Requirement: Schedule need

`needs_schedule()` SHALL return whether `list_required_items` needs the schedule of the matches. By default it MUST
return `False`, for a source that carries its own schedule.

#### Scenario: Source with its own schedule

- **WHEN** a caller calls `needs_schedule()` on `FootballDataOdds()`
- **THEN** it returns `False`

### Requirement: Request URL

`request_url(item)` SHALL return the URL to fetch an item from, adding any credential at the moment of the request. By
default it MUST return `item.url` unchanged.

#### Scenario: Default request URL

- **WHEN** a caller calls `request_url` of a source without an override on an item with URL `https://example.com/a.csv`
- **THEN** it returns `https://example.com/a.csv`

### Requirement: Raw items

A `RawItem` SHALL be an immutable record of `source`, `key` and `url`, where `url` is a web URL or a `file://` path
for a bundled file. Two items with equal `source`, `key` and `url` MUST be equal and hash the same, so a set of
declared items holds each item once.

#### Scenario: Duplicate declarations collapse

- **WHEN** a caller builds a set from two `RawItem('football_data', 'England_1_2024', 'a.csv')` objects and one
  `RawItem('football_data', 'Spain_1_2024', 'b.csv')`
- **THEN** the set has two members

### Requirement: Raw payloads

A `RawPayload` SHALL pair the fetched `item` with the `content` bytes of the response, kept verbatim and not parsed.

#### Scenario: Content kept verbatim

- **WHEN** a caller builds `RawPayload(item=item, content=b'league,year\nEngland,2024\n')`
- **THEN** `payload.content` equals those bytes and `payload.item` is `item`

### Requirement: Fetching payloads

`fetch_payloads(items, authorize)` SHALL read each item at the URL `authorize(item)` returns and return one
`RawPayload` per item in the order given. A `file://` URL MUST be read from disk. Every other URL MUST be read over
HTTP, concurrently with at most 20 connections, decoded and re-encoded as ISO-8859-1.

#### Scenario: Order kept

- **GIVEN** three files `a`, `b` and `c` on disk holding their own names
- **WHEN** a caller fetches items pointing at their `file://` URIs with `authorize` returning `item.url`
- **THEN** the payload contents are `b'a'`, `b'b'` and `b'c'` and each payload carries its own item

#### Scenario: URL taken from authorize

- **GIVEN** an item whose `url` is `https://example.invalid/never`
- **WHEN** a caller fetches it with an `authorize` that returns the `file://` URI of a file holding `content`
- **THEN** the payload content is `b'content'`

### Requirement: HTTP errors raise

`fetch_payloads` SHALL raise `aiohttp.ClientResponseError` when a server answers a request with an error status, and
MUST NOT return a payload for an error response. The error SHALL name the item's own URL and MUST NOT hold the URL
`authorize` returned, in its message or in a chained error, so a credential added at request time never reaches a
traceback or a log.

#### Scenario: Missing remote file

- **WHEN** a caller fetches an item whose server answers with status 404
- **THEN** `fetch_payloads` raises `aiohttp.ClientResponseError`

#### Scenario: Key kept out of the error

- **GIVEN** an `authorize` that adds `apiKey=secret` to the item URL
- **WHEN** the server answers with status 401
- **THEN** `fetch_payloads` raises `aiohttp.ClientResponseError` with status 401 whose message names the item URL
- **AND** `secret` appears nowhere in the formatted traceback

### Requirement: Reading CSV content

`read_csv_content(content)` SHALL decode CSV bytes as ISO-8859-1 and return a data frame whose columns are the names in
the first row. Rows that do not parse MUST be skipped rather than raise.

#### Scenario: Rows read from bytes

- **WHEN** a caller calls `read_csv_content(b'home,away\nArsenal,Chelsea\nEverton,Fulham\n')`
- **THEN** it returns a frame with columns `home` and `away`, two rows, and `home` equal to `Arsenal` and `Everton`

### Requirement: Snapshot output

`to_snapshots(payloads)` SHALL return a long data frame with one row per match and moment, carrying `event_status`,
`event_time`, the kick-off instant `date` in UTC, `league`, `division`, `year`, `home_team` and `away_team`, so that
`date + event_time` is the wall-clock instant of a snapshot. An odds source MUST also carry a `provider` column, one
column per market and the lines of "Odds lines".

#### Scenario: Statistics source builds moments

- **GIVEN** the `MyStats` example source of the `BaseStatsSource` documentation and one played match scored 2 to 1
- **WHEN** a caller calls `to_snapshots` with its payload
- **THEN** the event statuses are `postplay` and `preplay`, the post-play `home_score` is 2 and its `away_score` is 1

### Requirement: Sources perform no input or output

`list_index_items`, `read_catalogue`, `list_required_items` and `to_snapshots` SHALL only declare items and transform
payloads. The library performs all reading through `fetch_payloads`, so a source works on payloads built in memory.

#### Scenario: Transform without fetching

- **WHEN** a test passes a `RawPayload` built from bytes in memory to `FootballDataStats().to_snapshots`
- **THEN** it returns snapshots without any network request

### Requirement: Snapshot column definitions

`required_col(alias=None)` SHALL define a non-nullable column marked as part of the snapshot identity.
`optional_col(include, fixed, alias=None)` SHALL define a nullable column whose metadata records the event statuses
`include` at which it is meaningful and whether it is `fixed` within a match.

#### Scenario: Required column

- **WHEN** a schema declares `home_team: str = required_col()`
- **THEN** the column is not nullable and its metadata has `snapshot` set to `True`

#### Scenario: Optional column metadata

- **WHEN** a schema declares `stadium_capacity: float = optional_col(include=['preplay'], fixed=True)`
- **THEN** the column metadata has `include` equal to `['preplay']` and `fixed` equal to `True`

### Requirement: Schema metadata accessors

A snapshot schema SHALL list its snapshot identity columns through `list_snapshot_cols()` and return the `include`,
`fixed` and `snapshot` metadata of a column through `get_col_metadata(col)`, empty when the column carries none.

#### Scenario: Identity columns listed

- **WHEN** a caller calls `list_snapshot_cols()` on a statistics schema declaring `date`, `league`, `division`,
  `year`, `home_team` and `away_team` with `required_col`
- **THEN** the result holds `event_status`, `event_time` and those six columns

### Requirement: Event status and time validation

`BaseStatsSchema` and `BaseOddsSchema` SHALL require the columns `event_status` and `event_time`. Validation MUST raise
`pandera.errors.SchemaError` when a status is not `preplay`, `inplay` or `postplay`, when a pre-play time is negative,
when an in-play time is not positive, or when a post-play time is not zero.

#### Scenario: Unknown status

- **WHEN** a row of valid snapshots gets the status `halftime` and the schema validates the frame
- **THEN** validation raises `SchemaError`

#### Scenario: In-play at minute zero

- **WHEN** an `inplay` row gets an event time of zero and the schema validates the frame
- **THEN** validation raises `SchemaError`

#### Scenario: Post-play with a minute

- **WHEN** a `postplay` row gets an event time of ten minutes and the schema validates the frame
- **THEN** validation raises `SchemaError`

### Requirement: Snapshot uniqueness

Schema validation SHALL raise `pandera.errors.SchemaError` when two rows share the same values in every snapshot
identity column.

#### Scenario: Duplicated row

- **WHEN** a frame of valid snapshots gets a copy of its first row appended and the schema validates it
- **THEN** validation raises `SchemaError`

### Requirement: Strict columns

Schema validation SHALL be strict. It MUST raise `pandera.errors.SchemaError` or `pandera.errors.SchemaErrors` for a
column the schema does not declare, and `pandera.errors.SchemaError` for a missing required column. A valid frame MUST
be returned unchanged.

#### Scenario: Undeclared column

- **WHEN** a frame of valid snapshots gets a column `unexpected` and the schema validates it
- **THEN** validation raises `SchemaError` or `SchemaErrors`

#### Scenario: Missing required column

- **WHEN** a frame of valid snapshots loses `home_team` and the schema validates it
- **THEN** validation raises `SchemaError`

#### Scenario: Valid frame

- **WHEN** the schema validates a frame of valid statistics snapshots
- **THEN** the returned frame equals the input

### Requirement: Odds schema markets

`BaseOddsSchema.list_odds_cols()` SHALL return every declared column that is neither a snapshot identity column,
`provider`, nor a line column ending in `_line_<period>`. Validation MUST raise `pandera.errors.SchemaError` when a
`postplay` row carries a price in any of these columns, or when a price is not greater than one.

#### Scenario: Price after the match

- **WHEN** a `postplay` row of valid odds snapshots gets the price 1.23 in every market column and the schema
  validates the frame
- **THEN** validation raises `SchemaError`

#### Scenario: A price that is not decimal

- **WHEN** a `preplay` row of valid odds snapshots gets the price 0.8 in a market column and the schema validates the
  frame
- **THEN** validation raises `SchemaError`

#### Scenario: Lines are not prices

- **WHEN** a caller lists the odds columns of a schema declaring `total_over_regulation`, `total_under_regulation` and
  `total_line_regulation`
- **THEN** it returns `['total_over_regulation', 'total_under_regulation']`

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
`decimal` as the default. The prices its `to_snapshots` returns SHALL be converted to decimal before validation, and
its lines SHALL be left unchanged.

#### Scenario: American prices become decimal

- **GIVEN** an odds source with `odds_format = 'american'` whose snapshots price `moneyline_home_game` at -200
- **WHEN** a dataloader reads its snapshots
- **THEN** the price is 1.5
