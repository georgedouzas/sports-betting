# Proposal

## Why

`download` makes each request once, so one transient server failure stops a whole extraction. football-data.co.uk
answered `504` twice during the 0.17.0 release, failing the documentation build each time (#179).

## What Changes

- `download` retries a request that fails with 429, 502, 503 or 504, a dropped connection or a timeout, up to three
  more times with waits of 1, 2 and 4 seconds or the `Retry-After` the server names. Every other error raises at once,
  still naming the URL without its query string.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/source-contract`: transient failures are retried.

## Impact

- `src/sportsbet/sources/_fetcher.py` and `tests/sources/test_fetcher.py`.
- A download that keeps failing takes up to 7 seconds longer before it raises.
