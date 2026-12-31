# Tasks

## 1. The cache in download

- [ ] 1.1 Write the failing tests in `tests/sources/test_fetcher.py`: a cached URL asked for once over two calls, an
  entry older than `max_age` downloaded again (set its mtime with `os.utime`), a 404 leaving the directory empty, a
  `file://` URI leaving it empty, `max_age=0` raising `ValueError`, and `secret` in neither the names nor the contents
  of the directory after a download with a key in the query and a header. Verify they fail before the change.
- [ ] 1.2 Add the frozen dataclass `DownloadCache` to `src/sportsbet/sources/_fetcher.py` with `directory` and
  `max_age`, checking `max_age` in `__post_init__`, with a public docstring and a doctest that builds one in a temporary
  directory and downloads a `file://` URI through it. Re-export it from `sportsbet.sources`.
- [ ] 1.3 Add the keyword-only `cache` to `download`: read the fresh entries before opening a session, download the
  rest, and write their bodies through a temporary file and `os.replace` once every download returned. Update the
  `download` docstring `Args`. Verify the tests of 1.1 and every existing fetcher test pass.

## 2. Sources

- [ ] 2.1 Write the failing tests, one per source module, that a source built with a cache reads an item once over two
  `get_data` calls, using the existing local fixtures of each test file.
- [ ] 2.2 Give `FootballDataStatsSource`, `FootballDataOddsSource`, `NBAStatsSource` and `EuroLeagueStatsSource` an
  `__init__` taking `cache: DownloadCache | None = None`, and `OddsApiOddsSource` the same keyword, each stored
  unmodified and passed to every `download` call, the catalogue downloads included. Update each class docstring
  `Args`. Verify the tests of 2.1 and the source tests pass.

## 3. MCP

- [ ] 3.1 Write the failing tests in `tests/mcp/`: `build_dataloader` with `cache_dir` and `cache_max_age` gives both
  sources the same `DownloadCache`, without them both caches are `None`, and the four selection tools list both in
  their input schema.
- [ ] 3.2 Add `cache_dir` and `cache_max_age` to `build_dataloader`, its docstring, the `Selection` the tools take and
  their schemas. Verify the tests of 3.1 and the parity test pass.

## 4. Documentation

- [ ] 4.1 In `docs/overview/user_guide/sources.md`, describe `DownloadCache` and `download(cache=...)`, what is never
  written, and when to set `max_age`. In `docs/examples/sources/plot_custom_source.py`, pass `cache` through to
  `download`. Describe the two MCP arguments in the MCP guide. Verify with the strict docs build.

## 5. Gate

- [ ] 5.1 Run the full gate in order: formatting twice, `pdm run checks`, the strict docs build, then
  `env -u ODDS_API_KEY pdm run tests`. Read each verdict from the nox session summary lines on 3.12, 3.13 and 3.14.

## Workflow follow-up

- Archive the change and close #192 with a comment naming the commit.
