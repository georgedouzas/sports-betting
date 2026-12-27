# Tasks

## 1. Rename

- [x] 1.1 Rename the seven shipped classes and their exports in `src/sportsbet/sources`, and every import and mention in `src`, `tests`, `docs` and `README.md`, by whole word
- [x] 1.2 Rename the test doubles and the documented example sources to `<Name><Kind>Source`
- [x] 1.3 Change `EuroLeagueStatsSource.name` to `euro_league`, and key `STATS_SOURCES`, `ODDS_SOURCES` and `KEYED_SOURCES` in `mcp/_builders.py` by `name`, updating the MCP docstrings, docs and tests that pass `football-data`, `euroleague` or `odds-api`
- [x] 1.4 Rename the mentions in the main specs under `openspec/specs`, leaving the archive as it is
- [x] 1.5 Search for each old class name and source name over the repository, the archive and `CHANGELOG.md` excepted, and confirm none is left

## 2. Constitution

- [x] 2.1 Add the rule for source class names and their `name` to Naming, with an example and a counter-example, rename the old names in its examples, bump to 16.1.0 and add the Sync Impact Report entry

## 3. Tests and gate

- [x] 3.1 Add a test to `tests/sources/test_base.py` that each shipped source ends in `StatsSource` or `OddsSource` matching its base class, and that its `name` is the rest of its class name in snake case
- [x] 3.2 Run the gate: formatting twice, checks, docs build, tests
