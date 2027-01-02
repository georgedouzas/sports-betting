## MODIFIED Requirements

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

## ADDED Requirements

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
