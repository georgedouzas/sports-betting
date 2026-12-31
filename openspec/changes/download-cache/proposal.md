# Proposal

## Why

Every extraction downloads every season again, though a closed season never changes. Training data for ten leagues
over twenty years asks football-data for hundreds of files on each run, and a vendor that charges per request, such as
The Odds API, is paid again for the same historical snapshot (#192).

## What Changes

- `sportsbet.sources` offers `DownloadCache(directory, max_age=None)`, the directory a caller chooses and the most
  seconds an entry is read back, `None` for no limit.
- `download` takes `cache`. A URL the cache holds, younger than `max_age`, is read from disk with no request and takes
  no pacing turn. Any other URL is downloaded as before, and a body that arrived whole is then written to the cache.
  Without `cache` nothing is read from or written to disk, so no call changes.
- An entry is named by the SHA-256 of its URL and holds the body alone, so neither a key in a query nor a header value
  lands on disk. Headers are not part of the name. An error is never cached, and a `file://` URL is never cached.
- Every shipped source that downloads over the network, `FootballDataStatsSource`, `FootballDataOddsSource`,
  `NBAStatsSource`, `EuroLeagueStatsSource` and `OddsApiOddsSource`, takes `cache` and passes it to every `download`.
- The MCP data selection tools and `build_dataloader` take `cache_dir` and `cache_max_age`, and give one cache to both
  sources of the dataloader.
- The user guide shows a cached extraction, and the custom source guide passes `cache` through.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/source-contract`: `download` reads and writes an opt-in cache that keeps no secret, and the shipped sources
  take it.
- `interfaces/mcp-server`: the data selection tools and `build_dataloader` take the cache settings.

## Impact

- `src/sportsbet/sources/_fetcher.py`: `DownloadCache` and the cache reads and writes in `download`.
- `src/sportsbet/sources/_stats/_football_data.py`, `_odds/_football_data.py`, `_common/_football_data.py`,
  `_stats/_nba.py`, `_stats/_euroleague.py`, `_odds/_odds_api.py`: a `cache` parameter passed to `download`.
- `src/sportsbet/sources/__init__.py`: re-exports `DownloadCache`.
- `src/sportsbet/mcp/_builders.py` and `_server.py`: `cache_dir` and `cache_max_age`.
- `docs/overview/user_guide/sources.md`, `docs/examples/sources/plot_custom_source.py`, the MCP guide.
- No new dependency. `hashlib`, `os.replace` and `tempfile` are in the standard library.
