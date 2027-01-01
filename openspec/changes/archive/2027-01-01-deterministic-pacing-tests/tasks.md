# Tasks

## 1. Seams

- [x] 1.1 In `src/sportsbet/sources/_fetcher.py`, read the pacing clock through `_read_clock()` and wait for a turn
  through `_wait_turn(seconds)`, each a one-line private helper with its summary docstring. Verify every fetcher test
  still passes, unchanged.

## 2. Tests

- [x] 2.1 In `tests/sources/conftest.py`, add the typed `paced` fixture that patches `_read_clock` and `_wait_turn`
  with a virtual clock and returns the virtual start of each request.
- [x] 2.2 Rewrite `test_download_request_interval_spaces_requests` and `test_download_request_interval_holds_retries`
  to assert the recorded starts are at least `INTERVAL` apart, keeping the request count, the content and
  `waits == [1]`. Drop `CLOCK_TOLERANCE`, `_measure_gaps` and the arrival recording if nothing else reads them.
  Verify each test passes 50 times in a row with `pytest -p no:randomly --count`, or a loop, under `-n auto`.

## 3. Gate

- [x] 3.1 Run the full gate in order: formatting twice, `pdm run checks`, the strict docs build, then
  `env -u ODDS_API_KEY pdm run tests`. Read each verdict from the nox session summary lines on 3.12, 3.13 and 3.14.

## Workflow follow-up

- Archive the change and close #194 with a comment naming the commit.
