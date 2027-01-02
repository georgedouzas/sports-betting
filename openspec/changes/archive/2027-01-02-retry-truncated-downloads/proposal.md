# Proposal

## Why

`download` retries a dropped connection but not a body that stops short, since aiohttp raises `ClientPayloadError`
for a truncated body and that class derives from `ClientError`, not `ClientConnectionError`. A football-data reset
mid-file failed two example pages of a docs build that a rebuild then passed (#191).

## What Changes

- `download` sends a request again when the body it reads is cut short, after 1, 2 and 4 seconds like a dropped
  connection, and raises the last `aiohttp.ClientPayloadError` if the body is still cut short after the third retry.
- The retry keeps the headers and takes its turn under `request_interval`, as every retry already does.
- The `download` docstring names a truncated body among the failures that pass.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/source-contract`: "Transient failures are retried" counts a truncated body as a failure that passes.

## Impact

- `src/sportsbet/sources/_fetcher.py`: `_download_remote_content` catches `aiohttp.ClientPayloadError` beside the
  connection errors, and `download`'s docstring names it.
- `tests/sources/conftest.py`: a local server that announces a longer body than it sends, once, then the whole body.
- `tests/sources/test_fetcher.py`: the regression tests.
- No new dependency and no change to any source.
