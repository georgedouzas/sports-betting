# Tasks

## 1. Retry

- [ ] 1.1 In `tests/sources/conftest.py`, add a `truncating_server` fixture whose handler announces a longer
  `Content-Length` than it writes and closes the connection, for the first N requests of each URL. Verify the existing
  fetcher tests still pass.
- [ ] 1.2 Write the failing tests in `tests/sources/test_fetcher.py`: a body truncated once is retried after a wait of 1
  second and returned, and a body truncated every time raises `aiohttp.ClientPayloadError` after four requests with
  the key header absent from the formatted traceback. Verify they fail before the change.
- [ ] 1.3 Catch `aiohttp.ClientPayloadError` beside `aiohttp.ClientConnectionError` and `TimeoutError` in
  `_download_remote_content`, and name a truncated body among the failures that pass in its docstring and in
  `download`'s. Verify the tests of 1.2 and the existing retry and pacing tests pass.

## 2. Gate

- [ ] 2.1 Run the full gate in order: formatting twice, `pdm run checks`, the strict docs build, then
  `env -u ODDS_API_KEY pdm run tests`. Read each verdict from the nox session summary lines on 3.12, 3.13 and 3.14.

## Workflow follow-up

- Archive the change and close #191 with a comment naming the commit.
