# Tasks

## 1. The pacer

- [ ] 1.1 Write the failing tests in `tests/sources/test_fetcher.py`: two calls sharing a `RequestPacer(0.2)` start
  their requests at least 0.2 seconds apart, two calls with `request_interval=60` each return within a second,
  `request_interval` and `pacer` together raise `ValueError` with no request received, `RequestPacer(0)` raises naming
  `request_interval`, and a pickled pacer keeps its interval. Verify they fail before the change.
- [ ] 1.2 Add `RequestPacer` to `src/sportsbet/sources/_fetcher.py`, with the private lock, schedule and
  `_reserve_start`, `__getstate__` and `__setstate__`, a public docstring and a doctest that reads two `file://` URIs
  through one pacer. Re-export it from `sportsbet.sources`.
- [ ] 1.3 Add the keyword-only `pacer` to `download`, build a pacer from `request_interval` when given one, and have
  `read_once` take its turns from the pacer with `time.monotonic()`. Update the `download` docstring. Verify the tests
  of 1.1 and every existing pacing and retry test pass.

## 2. Documentation

- [ ] 2.1 In `docs/overview/user_guide/sources.md`, describe `RequestPacer` beside `request_interval`, for a source that
  calls `download` more than once. In `docs/examples/sources/plot_custom_source.py`, show a paging source that takes
  `pacer` and passes it to each call. Verify with the strict docs build.

## 3. Gate

- [ ] 3.1 Run the full gate in order: formatting twice, `pdm run checks`, the strict docs build, then
  `env -u ODDS_API_KEY pdm run tests`. Read each verdict from the nox session summary lines on 3.12, 3.13 and 3.14.

## Workflow follow-up

- Archive the change, close #193 with a comment naming the commit, and tell #140 and #142 the pacer is released.
