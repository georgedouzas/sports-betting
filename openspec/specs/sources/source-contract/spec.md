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

- **WHEN** a user reads `name` and `sport` of `FootballDataStatsSource()`
- **THEN** they are `football_data` and `soccer`
- **AND** the source has no `kind` attribute

#### Scenario: Multi-sport odds vendor

- **WHEN** a user reads `sport` of `OddsApiOddsSource(key_env='ODDS_API_KEY', markets=['h2h'])`
- **THEN** it is `None`

### Requirement: Abstract source contract

`BaseSource` SHALL provide the public `get_items` and `get_data`. A source SHALL implement exactly two methods:
`_get_items(param_grid)`, which returns the items the grid may select, and `_get_data(items)`, which returns the long
snapshots of the items. Instantiating a source class that leaves either method unimplemented MUST raise `TypeError`.

#### Scenario: Base class cannot be instantiated

- **WHEN** a user calls `BaseSource()`
- **THEN** Python raises `TypeError` whose message mentions `abstract`

#### Scenario: Items without a way to get their data

- **WHEN** a user instantiates a `BaseStatsSource` subclass that implements `_get_items` only
- **THEN** Python raises `TypeError` whose message mentions `_get_data`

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

`get_data` SHALL return a long data frame with one row per match and moment, carrying `event_status`, `event_time` in
whole minutes as an integer, the kick-off instant `date` as a UTC timestamp, `league`, `division`, `year`,
`home_team` and `away_team`, so that `date + event_time` is the wall-clock instant of a snapshot. An odds source MUST
also carry a `provider` column, one column per market and the lines of "Odds lines".

#### Scenario: Statistics source builds moments

- **GIVEN** the `MyStatsSource` example source of the `BaseStatsSource` documentation and one played match scored 2 to 1
- **WHEN** a caller gets the data of its items
- **THEN** the event statuses are `preplay` and `postplay`, and the post-play `home_score` is 2

#### Scenario: One type for every source

- **WHEN** a caller gets the data of any bundled or network source
- **THEN** `date` has a UTC timestamp dtype and `event_time` an integer dtype

### Requirement: Statistics carry scores, not outcomes

A statistics source MUST carry the running score as `home_score` and `away_score` on its in-play and post-play rows,
the post-play one being the whole match with overtime and extra time. It SHALL carry each period score of "Score
columns" on the row of the moment the period ends, its in-play row there or else its post-play row. It MUST NOT carry a
column named as a market of the market model, since the dataloader settles those markets.

#### Scenario: No outcome columns

- **WHEN** the football-data statistics are transformed
- **THEN** no column is named `moneyline_home_regulation`

#### Scenario: The post-play score counts overtime

- **WHEN** a basketball game level at 80 after the fourth quarter is won 90 to 85 in overtime
- **THEN** its post-play `home_score` is 90 and its `home_score_regulation`, where supplied, is 80

#### Scenario: A half carried where it ends

- **WHEN** a soccer source reads a match with a half-time score
- **THEN** the half-time score is the `home_score` of its in-play row at 45 minutes, and its post-play row carries no
  `home_score_first_half`

### Requirement: Score columns

A statistics source SHALL name the score of a period `home_score_<period>` and `away_score_<period>`, with a period
of the market model. It SHALL supply the periods its feed records and no derived period, and it MUST NOT supply a
`game` score where the feed does not say whether overtime was played.

#### Scenario: Quarters, not halves

- **WHEN** a basketball source reads a feed that records the four quarters and the extra periods
- **THEN** its post-play rows carry `home_score_first_quarter` to `home_score_fourth_quarter` and
  `home_score_overtime`, and no `home_score_first_half`

### Requirement: Odds lines

An odds source SHALL quote the line of each line market it prices in the column the market names as its line,
`total_line_<period>` or `spread_line_<period>` for the score and `{statistic}_total_line_<period>` or
`{statistic}_spread_line_<period>` for another statistic, on the same row as the prices. A handicap line SHALL be given
from the home team's side, so a home team giving one and a half goals has the line -1.5. A row that prices a line
market without its line MUST NOT occur.

#### Scenario: A totals price carries its line

- **WHEN** a source quotes over 220.5 at 1.91 and under 220.5 at 1.91 for a full basketball game
- **THEN** the row has `total_over_game` 1.91, `total_under_game` 1.91 and `total_line_game` 220.5

#### Scenario: A corners price carries its line

- **WHEN** a source quotes over 9.5 corners at 1.85 for a soccer match
- **THEN** the row has `corners_total_over_regulation` 1.85 and `corners_total_line_regulation` 9.5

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
Every other URL MUST be read over HTTP, concurrently with at most `max_connections` connections, decoded and re-encoded
as ISO-8859-1. A URL given more than once MUST be read once and answered at each place.

#### Scenario: Order kept

- **GIVEN** three files `a`, `b` and `c` on disk holding their own names
- **WHEN** a caller downloads their `file://` URIs in the order `c`, `a`, `b`
- **THEN** it returns `b'c'`, `b'a'` and `b'b'`

#### Scenario: Repeated URL

- **WHEN** a caller downloads the same `file://` URI twice
- **THEN** both places hold its bytes

### Requirement: Item selection by param_grid

`get_items(*, param_grid=None)` SHALL return the items whose `params` match the grid, in the source's order. Without a
grid it SHALL return every item. A grid SHALL be a dictionary of lists, or a list of such dictionaries matched as their
union. An item SHALL match a dictionary when each key its `params` carry holds a listed value, so a key the `params`
lack does not constrain it. A grid of another form MUST raise `TypeError`. A key outside `GRID_KEYS` MUST raise
`ValueError` naming it.

#### Scenario: Selecting a season

- **GIVEN** a source holding England 2024 and Spain 2024
- **WHEN** a caller calls `get_items(param_grid={'league': ['England']})`
- **THEN** only the England 2024 item is returned

#### Scenario: A union of grids

- **WHEN** a caller calls `get_items(param_grid=[{'league': ['England']}, {'league': ['Spain']}])`
- **THEN** both items are returned

#### Scenario: A key the items lack

- **WHEN** a caller calls `get_items(param_grid={'league': ['England'], 'date': [pd.Timestamp('2024-08-16', tz='UTC')]})`
  on a source whose items carry no `date`
- **THEN** the England 2024 item is returned

#### Scenario: A value that is not a list

- **WHEN** a caller calls `get_items(param_grid={'league': 'England'})`
- **THEN** Python raises `TypeError`

#### Scenario: An unknown key

- **WHEN** a caller calls `get_items(param_grid={'leauge': ['England']})`
- **THEN** Python raises `ValueError`
- **AND** the message names `leauge` and the keys of `GRID_KEYS`

### Requirement: Data of every item by default

`get_data(*, items=None)` SHALL return the long snapshots of the items given. Without items it SHALL return the
snapshots of every item `get_items()` returns. Both arguments of `get_items` and `get_data` MUST be keyword-only.

#### Scenario: Every item by default

- **WHEN** a caller calls `SampleSoccerStatsSource().get_data()`
- **THEN** it returns the snapshots of England 2024 and Spain 2024

#### Scenario: Items passed by position

- **WHEN** a caller calls `SampleSoccerStatsSource().get_data([])`
- **THEN** Python raises `TypeError`

### Requirement: The keys a grid may name

`GRID_KEYS` SHALL name the keys a `param_grid` may name, in this order: `league`, `division`, `year`, `date`,
`event_status` and `event_time`. `check_param_grid(param_grid, keys)` SHALL return the grid as a list of dictionaries,
or `None` without a grid. It MUST raise `TypeError` for a grid of another form, and `ValueError` naming each key
outside `keys` and the keys allowed. Every source and the `DataLoader` SHALL check their grids through it.

#### Scenario: A dictionary becomes a list

- **WHEN** a caller calls `check_param_grid({'league': ['England']}, GRID_KEYS)`
- **THEN** it returns `[{'league': ['England']}]`

#### Scenario: A key outside the keys given

- **WHEN** a caller calls `check_param_grid({'date': [kickoff]}, ['league', 'division', 'year'])`
- **THEN** Python raises `ValueError` naming `date`

### Requirement: Listing the params

`get_all_params()` SHALL return the params a source can list, as a list of dictionaries, each one combination of
values a grid may select. By default it SHALL return the distinct `params` of `get_items()`, in the source's order. A
source MAY override it to list without a request, and MUST then list only keys whose values it knows in full.

#### Scenario: A catalogue listed

- **GIVEN** a source holding England 2024 and Spain 2024
- **WHEN** a caller calls `get_all_params()`
- **THEN** it returns `[{'league': 'England', 'division': 1, 'year': 2024}, {'league': 'Spain', 'division': 1,
  'year': 2024}]`

#### Scenario: Items sharing their params

- **GIVEN** a source holding a results item and a fixtures item of England 2024
- **WHEN** a caller calls `get_all_params()`
- **THEN** England 2024 is listed once

### Requirement: Required params

A source SHALL name in the `ClassVar` `required_params` the keys every dictionary of a grid must name, `[]` by
default. `get_items` MUST raise `ValueError` naming the missing keys when a dictionary of the grid lacks one, or when
there is no grid and `required_params` is not empty, before any request. A key outside `required_params` that a grid
leaves out SHALL allow every value.

#### Scenario: A required key left out

- **GIVEN** a source whose `required_params` is `['date']`
- **WHEN** a caller calls `get_items(param_grid={'league': ['England']})`
- **THEN** Python raises `ValueError` naming `date`

#### Scenario: No grid for a source requiring keys

- **GIVEN** a source whose `required_params` is `['date']`
- **WHEN** a caller calls `get_data()`
- **THEN** Python raises `ValueError` naming `date`, and nothing is requested

### Requirement: Source class names

Every source class SHALL be named `<Vendor><Kind>Source`, where `<Kind>` is `Stats` or `Odds`, the kind of its base
class. Its `name` SHALL be `<Vendor>` in snake case. The old names MUST NOT remain as aliases.

#### Scenario: The shipped sources

- **WHEN** a user imports the sources of `sportsbet.sources`
- **THEN** they are `SampleSoccerStatsSource`, `SampleSoccerOddsSource`, `FootballDataStatsSource`,
  `FootballDataOddsSource`, `NBAStatsSource`, `EuroLeagueStatsSource`, `OddsApiOddsSource`, `OddsRelayOddsSource`
  and `FootballOddsApiOddsSource`
- **AND** `FootballDataStats` and `OddsApi` are not importable from it

#### Scenario: The name is the vendor part

- **WHEN** a user reads `name` of `SampleSoccerStatsSource`, `FootballDataOddsSource`, `NBAStatsSource`,
  `EuroLeagueStatsSource`, `OddsApiOddsSource`, `OddsRelayOddsSource` and `FootballOddsApiOddsSource`
- **THEN** they are `sample_soccer`, `football_data`, `nba`, `euro_league`, `odds_api`, `odds_relay` and
  `football_odds_api`

### Requirement: Snapshot types are validated

`get_data` SHALL validate the snapshots a source returns against a declared schema of the event and identity columns.
A `date` without a time zone, an `event_time` that is not whole minutes, or a missing identity column MUST raise
`pandera.errors.SchemaError`. An empty frame, the data of no items, MUST pass.

#### Scenario: A date without a time zone is refused

- **GIVEN** a source whose `_get_data` returns `date` as a timestamp without a time zone
- **WHEN** a caller gets its data
- **THEN** a `pandera.errors.SchemaError` is raised

#### Scenario: A time delta is refused

- **GIVEN** a source whose `_get_data` returns `event_time` as `pd.Timedelta('0min')`
- **WHEN** a caller gets its data
- **THEN** a `pandera.errors.SchemaError` is raised

### Requirement: Default odds type

An odds source SHALL declare the class attribute `default_odds_type`, the provider a dataloader uses when no
`odds_type` is given. It has no default value. Defining a concrete odds source class without it MUST raise
`TypeError` naming the class. `FootballDataOddsSource` and `SampleSoccerOddsSource` SHALL declare `market_average`,
`OddsApiOddsSource` SHALL declare `pinnacle`, and `FootballOddsApiOddsSource` SHALL declare `betby`.

#### Scenario: A shipped odds source declares its default

- **WHEN** a caller reads `FootballDataOddsSource.default_odds_type`
- **THEN** it is `'market_average'`

#### Scenario: An odds source without a default is refused

- **WHEN** a caller defines a concrete subclass of `BaseOddsSource` without `default_odds_type`
- **THEN** a `TypeError` is raised whose message names the class and `default_odds_type`

### Requirement: Transient failures are retried

`download` SHALL send a request again when it fails with status 429, 502, 503 or 504, a dropped connection, a body
cut short or a timeout, up to 3 more times, waiting 1, 2 and 4 seconds, or the seconds a `Retry-After` header names.
A `Retry-After` beyond `max_retry_after`, default 60, and any other error status SHALL raise at once. A request a
server answered successfully SHALL NOT be sent again.

#### Scenario: A gateway time-out passes

- **GIVEN** a server that answers a URL with status 504 once and then with its content
- **WHEN** a caller downloads the URL
- **THEN** `download` returns the content

#### Scenario: A missing file is asked for once

- **GIVEN** a server that answers a URL with status 404
- **WHEN** a caller downloads the URL
- **THEN** `download` raises `aiohttp.ClientResponseError` after one request

#### Scenario: A failure that lasts raises

- **GIVEN** a server that answers a URL with status 503 every time
- **WHEN** a caller downloads the URL
- **THEN** `download` raises `aiohttp.ClientResponseError` with status 503 after four requests

#### Scenario: The server's wait is kept

- **GIVEN** a server that answers a URL with status 429 and `Retry-After: 3` once, and then with its content
- **WHEN** a caller downloads the URL
- **THEN** `download` waits 3 seconds before it asks again and returns the content

#### Scenario: A truncated body passes

- **GIVEN** a server that announces a longer body than it sends for a URL once, and then sends the whole content
- **WHEN** a caller downloads the URL
- **THEN** `download` waits 1 second, asks again and returns the content

#### Scenario: A body cut short every time raises

- **GIVEN** a server that announces a longer body than it sends for a URL every time
- **WHEN** a caller downloads the URL with `headers={'X-Api-Key': 'secret'}`
- **THEN** `download` raises `aiohttp.ClientPayloadError` after four requests
- **AND** `secret` appears nowhere in the formatted traceback

#### Scenario: A long wait the caller allows is kept

- **GIVEN** a server that answers a URL with status 429 and `Retry-After: 120` once, and then with its content
- **WHEN** a caller downloads the URL with `max_retry_after=3600`
- **THEN** `download` waits 120 seconds before it asks again and returns the content

#### Scenario: A wait beyond the allowed raises

- **GIVEN** a server that answers a URL with status 429 and `Retry-After: 120`
- **WHEN** a caller downloads the URL
- **THEN** `download` raises `aiohttp.ClientResponseError` with status 429 after one request, naming the 120 seconds

### Requirement: Request headers

`download` SHALL take `headers`, a mapping of header names to values, and send it with every request it reads over the
network, a retried request included. A `file://` URL MUST be read from disk as before. Without `headers`, `download`
SHALL send no header of its own beyond what the HTTP client adds.

#### Scenario: A key sent in a header

- **GIVEN** a server that records the headers of each request
- **WHEN** a caller downloads two of its URLs with `headers={'X-Api-Key': 'secret'}`
- **THEN** each request the server received carries `X-Api-Key: secret`

#### Scenario: A retried request keeps its headers

- **GIVEN** a server that answers a URL with status 504 once and then with its content, recording the headers
- **WHEN** a caller downloads the URL with `headers={'Authorization': 'Bearer secret'}`
- **THEN** both requests the server received carry `Authorization: Bearer secret`

### Requirement: Headers kept out of errors

No header name or value `download` was given SHALL appear in an error it raises, in its message or in any chained
error, so a key sent in a header never reaches a traceback or a log.

#### Scenario: A refused key stays hidden

- **GIVEN** a server that answers a URL with status 401
- **WHEN** a caller downloads the URL with `headers={'X-Api-Key': 'secret'}`
- **THEN** `download` raises `aiohttp.ClientResponseError` with status 401
- **AND** `secret` appears nowhere in the formatted traceback

#### Scenario: A lasting failure keeps the key hidden

- **GIVEN** a server that answers a URL with status 503 every time
- **WHEN** a caller downloads the URL with `headers={'X-Api-Key': 'secret'}`
- **THEN** `download` raises `aiohttp.ClientResponseError` with status 503 after four requests
- **AND** `secret` appears nowhere in the formatted traceback

### Requirement: Request pacing

`download` SHALL take `request_interval`, the fewest seconds between the start of any two requests one call sends over
the network, a retried request included. The default `None` SHALL send the requests at once. A `request_interval` that
is not a positive number SHALL raise `ValueError` naming it before any request is sent. The interval MUST NOT reach a
`file://` URL.

#### Scenario: Requests spaced by the interval

- **GIVEN** a server that records the moment each request arrives
- **WHEN** a caller downloads three of its URLs with `request_interval=0.2`
- **THEN** the server received three requests, each starting at least 0.2 seconds after the one before it

#### Scenario: A retry waits for its turn

- **GIVEN** a server that answers a URL with status 504 once and then with its content
- **WHEN** a caller downloads the URL and a second URL of the server with `request_interval=0.2`
- **THEN** the three requests the server received each start at least 0.2 seconds after the one before it

#### Scenario: An interval that is not positive is refused

- **WHEN** a caller downloads a URL with `request_interval=0`
- **THEN** `download` raises `ValueError` naming `request_interval`, and the server received no request

#### Scenario: Files on disk ignore the interval

- **GIVEN** three files on disk
- **WHEN** a caller downloads their `file://` URIs with `request_interval=60`
- **THEN** `download` returns their bytes without waiting

### Requirement: Statistic count columns

A statistics source that records a count other than the score SHALL carry it as it carries the score: the running
count as `home_<statistic>` and `away_<statistic>` on its in-play and post-play rows, and the count of each period it
records as `home_<statistic>_<period>` and `away_<statistic>_<period>` on the row of the moment the period ends. It
SHALL name the statistic in snake case, by the names the bundled sources use where one fits.

#### Scenario: Corners carried like goals

- **WHEN** a soccer source reads a match with 6 home and 5 away corners
- **THEN** its post-play row has `home_corners` 6, `away_corners` 5, `home_corners_regulation` 6 and
  `away_corners_regulation` 5

### Requirement: Connection limit

`download` SHALL take `max_connections`, the most connections one call opens at once over the network, default 20. A
`max_connections` that is not a positive whole number SHALL raise `ValueError` naming it before any request is sent.

#### Scenario: One connection at a time

- **GIVEN** a server that records how many requests it serves at once
- **WHEN** a caller downloads three of its URLs with `max_connections=1`
- **THEN** the server served one request at a time

#### Scenario: A limit that is not positive is refused

- **WHEN** a caller downloads a URL with `max_connections=0`
- **THEN** `download` raises `ValueError` naming `max_connections`, and the server received no request
