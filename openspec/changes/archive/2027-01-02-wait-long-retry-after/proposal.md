# Proposal

## Why

`download` caps a server's `Retry-After` at 60 seconds and gives up after three retries. FootballOddsAPI answers a key
over its hourly limit with the time left until the reset, up to an hour, so a long download fails after a few minutes
and loses what it read (#185, #211).

## What Changes

- `download` takes `max_retry_after`, default 60, and waits a `Retry-After` up to it.
- A `Retry-After` beyond `max_retry_after` raises at once, naming the wait, rather than asking again too soon.
- `FootballOddsApiOddsSource` allows an hour.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/source-contract`: "Transient failures are retried" waits up to `max_retry_after` and raises beyond it.
- `sources/football-odds-api`: "Key in a header" waits a `Retry-After` of up to an hour.

## Impact

- `src/sportsbet/sources/_fetcher.py` and `src/sportsbet/sources/_odds/_football_odds_api.py`.
- The fetcher and source tests, and the sources guide.
