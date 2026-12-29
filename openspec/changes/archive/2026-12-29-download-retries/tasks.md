# Tasks

Each group ends green on `pdm run formatting`, `pdm run checks`, `pdm run docs build` and `pdm run tests`, read from
the nox session summary line.

## 1. Retries

- [x] 1.1 Add the three scenarios as tests in `tests/sources/test_fetcher.py`, against a locally served page and with
  the waits patched to zero. Verify the first and the third fail first.
- [x] 1.2 Retry the transient failures in `_download_remote_content`, keeping the error that names the URL without
  its query, and honour `Retry-After`.
- [x] 1.3 Run the full gate and record the result.
