# Proposal

## Why

`test_download_request_interval_spaces_requests` and `test_download_request_interval_holds_retries` measure the gaps
between the moments a local server receives requests and allow 10 ms of slack. A new TCP connection or the Windows
timer resolution shifts an arrival by more than that on a loaded runner, so both have failed on Windows and macOS and
passed on rerun, in the 0.20.0 release run and under the parallel suite locally, while the pacing was correct (#194).
CI passes on a rerun, so this is low priority.

## What Changes

- The pacing waits go through a seam a test can replace, as the retry waits already go through `_sleep`.
- A `paced` fixture gives the fetcher a virtual clock that moves forward only when the code waits, and records the
  start of each request on that clock.
- The two tests assert those starts are at least the interval apart, with no tolerance, and keep their checks of the
  request count and the content. They stop reading the server's arrival times.

No behavior changes, so no spec changes.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

None.

## Impact

- `src/sportsbet/sources/_fetcher.py`: the pacing reads the clock and waits through two private helpers.
- `tests/sources/conftest.py`: the `paced` fixture, and the server stops recording arrivals if nothing else reads them.
- `tests/sources/test_fetcher.py`: the two pacing tests, `INTERVAL`, `CLOCK_TOLERANCE` and `_measure_gaps`.
