# Proposal

## Why

`download` opens up to 20 connections at once, fixed in the library, while OddsRelay caps the requests it serves side by
side below that and asked for 8 (#142, #213).

## What Changes

- `download` takes `max_connections`, default 20, the most connections one call opens at once over the network.
- A value that is not a positive whole number raises `ValueError` naming it before any request is sent.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/source-contract`: "Downloading" reads over at most `max_connections` connections, and a new requirement
  defines the argument.

## Impact

- `src/sportsbet/sources/_fetcher.py`: the argument, its check and the connector limit.
- `tests/sources/conftest.py`: a server that answers requests side by side and records the most it served at once.
- `tests/sources/test_fetcher.py`: the limit is kept, and a bad value is refused.
