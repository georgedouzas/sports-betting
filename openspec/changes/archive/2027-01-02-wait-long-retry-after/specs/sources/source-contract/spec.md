## MODIFIED Requirements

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
