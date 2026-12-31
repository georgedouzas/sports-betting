# Tasks

## 1. Shared reader

- [ ] 1.1 Move `src/sportsbet/sources/_common/_basketball.py` to `_common/_season.py`, make `_build_snapshots` take the
  period score columns, point `EuroLeagueStatsSource` at it, and verify `tests/sources/stats/test_euroleague.py` and
  `test_nba.py` pass unchanged.
- [ ] 1.2 Add `_common/_espn.py` with `_EspnLeague` and the season list, month item and game reading functions lifted
  from `_stats/_nba.py`, reduce `NBAStatsSource` to its league settings, and verify `test_nba.py` passes unchanged.

## 2. Sources

- [ ] 2.1 Add `NHLStatsSource` in `_stats/_nhl.py` with the hockey period reader, record payloads shaped like the
  December 2026 scoreboard in `tests/sources/stats/test_nhl.py`, and verify every scenario of `sources/nhl` with a test.
- [ ] 2.2 Add `NFLStatsSource` in `_stats/_nfl.py`, and verify every scenario of `sources/nfl` with a test in
  `tests/sources/stats/test_nfl.py`.
- [ ] 2.3 Add `MLBStatsSource` in `_stats/_mlb.py` with the innings reader and the `hits` and `errors` counts, and
  verify every scenario of `sources/mlb` with a test in `tests/sources/stats/test_mlb.py`.
- [ ] 2.4 Give each new class a docstring with a doctest of its identity and an empty `get_data`, as `NBAStatsSource`
  has, and verify the doctest run passes.

## 3. Surfaces

- [ ] 3.1 Re-export the three sources from `sportsbet.sources`, add them to `STATS_SOURCES` in `sportsbet.mcp`, and
  verify the source-contract and mcp-server scenarios and the parity test pass.
- [ ] 3.2 Add a section per source to `docs/overview/user_guide/sources.md` with an executed block printing its name,
  its sport and its items' years, and verify `pdm run docs build` passes in strict mode.

## 4. Gate

- [ ] 4.1 Run `pdm run formatting`, `pdm run checks`, `pdm run docs build` and `pdm run tests`, and verify each nox
  session summary reports success.

## Workflow follow-up

- Apply set-and-innings-periods first, since the innings and the shootout periods come from it.
