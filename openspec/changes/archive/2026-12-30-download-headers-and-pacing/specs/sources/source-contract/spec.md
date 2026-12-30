# Spec Delta

## ADDED Requirements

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
