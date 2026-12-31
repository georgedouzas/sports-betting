## ADDED Requirements

### Requirement: Download cache

`download` SHALL take `cache`, a `DownloadCache` of a directory and a `max_age` in seconds or `None`. A URL the cache
holds, written less than `max_age` seconds ago or at any time when `max_age` is `None`, SHALL be read from disk with no
request. Any other network URL SHALL be downloaded and, once its body arrived whole, written to the cache. Without
`cache`, `download` SHALL read and write nothing on disk.

#### Scenario: A cached URL is not asked for again

- **GIVEN** a server that records each request and a cache in an empty directory
- **WHEN** a caller downloads a URL of the server with the cache twice
- **THEN** both calls return the content and the server received one request

#### Scenario: An old entry is downloaded again

- **GIVEN** a cache with `max_age=60` that holds a URL written 120 seconds ago
- **WHEN** a caller downloads the URL with the cache
- **THEN** the server receives a request and the entry holds the new content

#### Scenario: A failure is not cached

- **GIVEN** a server that answers a URL with status 404 and a cache in an empty directory
- **WHEN** a caller downloads the URL with the cache
- **THEN** `download` raises `aiohttp.ClientResponseError` and the directory stays empty

#### Scenario: A file on disk is not cached

- **GIVEN** a file on disk and a cache in an empty directory
- **WHEN** a caller downloads its `file://` URI with the cache
- **THEN** `download` returns its bytes and the directory stays empty

#### Scenario: A max age that is not positive is refused

- **WHEN** a caller builds `DownloadCache(directory, max_age=0)`
- **THEN** it raises `ValueError` naming `max_age`

### Requirement: Cache keeps no secret

An entry SHALL be named by the SHA-256 of its URL and SHALL hold the body alone. No header name or value and no URL
query SHALL appear in a name or a content of the cache directory, and the headers SHALL NOT be part of an entry's name.
An entry SHALL be written whole or not at all, so an interrupted write leaves no entry.

#### Scenario: A key in the query stays off disk

- **GIVEN** a cache in an empty directory
- **WHEN** a caller downloads `<server>/odds?apiKey=secret` with the cache and `headers={'X-Api-Key': 'secret'}`
- **THEN** `secret` appears in no file name and no file content under the directory

### Requirement: Sources take a cache

`FootballDataStatsSource`, `FootballDataOddsSource`, `NBAStatsSource`, `EuroLeagueStatsSource` and
`OddsApiOddsSource` SHALL take `cache`, a `DownloadCache` or `None` by default, store it unmodified, and pass it to
every `download` they make.

#### Scenario: A source reads a season once

- **GIVEN** a statistics source built with a cache in an empty directory, served from a local server
- **WHEN** a caller reads the data of one item twice
- **THEN** both reads return the same frame and the server received one request for the item
