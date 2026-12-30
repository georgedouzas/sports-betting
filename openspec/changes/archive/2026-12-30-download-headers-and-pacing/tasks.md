# Tasks

## 1. Request headers

- [x] 1.1 In `tests/sources/conftest.py`, let the local status server record the headers and the arrival time of each
  request it receives. Verify the existing fetcher tests still pass with `env -u ODDS_API_KEY pdm run tests`.
- [x] 1.2 Write the failing tests for "Request headers" and "Headers kept out of errors" in
  `tests/sources/test_fetcher.py`: a key header received on two URLs, a retried request keeping it, and `secret` absent
  from the traceback of a 401 and of a lasting 503. Verify they fail before the change.
- [x] 1.3 Add the keyword-only `headers` to `download` and pass it to the `ClientSession`, keeping `_hide_query`'s
  empty header mapping. Update the `download` docstring `Args`. Verify the tests of 1.2 pass.

## 2. Request pacing

- [x] 2.1 Write the failing tests for "Request pacing": three URLs spaced by 0.2 seconds, a retry waiting for its slot
  with the retry waits stubbed, `request_interval=0` raising `ValueError` with no request received, and `file://` URIs
  read without waiting. Verify they fail before the change.
- [x] 2.2 Add the keyword-only `request_interval` to `download`: check it is positive before opening a session, and
  give each attempt a slot from a pacer shared by the call, waiting through its own helper rather than `_sleep`. Update
  the `download` docstring. Verify the tests of 2.1 and the existing retry tests pass.

## 3. Documentation

- [x] 3.1 In `docs/overview/user_guide/sources.md`, describe `headers` and `request_interval` where the guide
  introduces `download`, and rewrite rule 4 so a key goes in a header or the query inside `_get_data`. Verify with
  `env -u ODDS_API_KEY DISABLE_MKDOCS_2_WARNING=true pdm run properdocs build --strict`.
- [x] 3.2 In `docs/examples/sources/plot_custom_source.py`, show in its commented-out network snippet an odds source that
  reads its key from the environment and calls `download(urls, headers=..., request_interval=...)`. Rule 4 matches the
  guide. Verify the strict docs build again.

## 4. Gate

- [x] 4.1 Run the full gate in order: formatting twice, `pdm run checks`, the strict docs build, then
  `env -u ODDS_API_KEY pdm run tests`. Read each verdict from the nox session summary lines on 3.12, 3.13 and 3.14.

## Workflow follow-up

- Archive the change, close #186 with a comment naming the commit, and tell #140, #142, #171 and #185 the header and
  the rate are released.
