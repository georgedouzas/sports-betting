## MODIFIED Requirements

### Requirement: Request pacing

`download` SHALL take `request_interval`, the fewest seconds between the start of any two requests one call sends over
the network, a retried request included, or `pacer`, a `RequestPacer` whose interval holds across every call that
shares it. With neither, the requests SHALL go at once. An interval that is not positive, or both arguments given,
SHALL raise `ValueError` before any request. Pacing MUST NOT reach a `file://` URL.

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

#### Scenario: Both an interval and a pacer are refused

- **WHEN** a caller downloads a URL with `request_interval=0.2` and `pacer=RequestPacer(0.2)`
- **THEN** `download` raises `ValueError` naming both, and the server received no request

## ADDED Requirements

### Requirement: Shared request pacer

`RequestPacer` SHALL take `request_interval`, a positive number of seconds, store it unmodified, and raise `ValueError`
naming it otherwise. The calls sharing a pacer SHALL start their requests at least the interval apart, across calls
and threads. A pacer SHALL pickle and unpickle to the same interval with a schedule that starts afresh.

#### Scenario: Two calls keep the interval between them

- **GIVEN** a server that records the moment each request arrives and a `RequestPacer(0.2)`
- **WHEN** a caller downloads one URL with the pacer and then a second URL with the same pacer
- **THEN** the second request starts at least 0.2 seconds after the first

#### Scenario: Calls without a shared pacer start at once

- **GIVEN** a server that records the moment each request arrives
- **WHEN** a caller downloads one URL with `request_interval=60` and then a second URL with `request_interval=60`
- **THEN** both calls return within a second

#### Scenario: A pacer survives a pickle

- **WHEN** a caller pickles and unpickles `RequestPacer(3)`
- **THEN** the result's `request_interval` is 3
