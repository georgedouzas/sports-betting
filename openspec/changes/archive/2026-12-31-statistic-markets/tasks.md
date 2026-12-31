# Tasks

## 1. Market model

- [x] 1.1 Write the failing tests in `tests/core/test_markets.py` for "Market statistics", "Statistic lines",
  "Statistic settlement" and the corners group of "Complementary groups". Verify they fail.
- [x] 1.2 In `src/sportsbet/core/_markets.py`, give `Market` the field `statistic`, `score` by default, and the
  properties `name` and `line`. Read names from the right in `parse_market`, accept prefixed lines in `is_line`, settle
  on `home_<statistic>_<period>` in `settle_markets` and key `group_markets` by statistic. Update the docstrings and
  their examples. Verify the tests of 1.1 and the existing market tests pass.

## 2. Dataloader

- [x] 2.1 Write the failing tests in `tests/dataloaders/test_dataloader.py` for "Statistic markets are settled": a
  corners total post play and one in play from a 45-minute row, with sources of the test's own. Verify they fail.
- [x] 2.2 In `src/sportsbet/dataloaders/_dataloader.py`, pass every statistic's counts to `settle_markets`, read the
  ended periods and the running counts of each statistic the markets settle on, and name the statistic in the error
  for one nobody counts. Verify the tests of 2.1 and the existing dataloader tests pass.

## 3. Sources

- [x] 3.1 Write the failing tests for "Football-data counts" in `tests/sources/common/test_football_data.py`: corners
  on the post-play row, and a season without them carrying no column. Verify they fail.
- [x] 3.2 In `src/sportsbet/sources/_common/_football_data.py`, carry the six counts on the post-play rows, running and
  regulation, only in the seasons that record them. Verify the tests of 3.1 and the existing football-data tests pass.
- [x] 3.3 Write the failing tests for "NBA team counts" in `tests/sources/stats/test_nba.py`: rebounds of a game, and a
  game without team statistics. Verify they fail.
- [x] 3.4 In `src/sportsbet/sources/_stats/_nba.py` and `src/sportsbet/sources/_common/_basketball.py`, read the
  three counts from ESPN and carry them on the post-play rows, running and `game`. Verify the tests of 3.3 and the
  existing NBA and EuroLeague tests pass.

## 4. Documentation

- [x] 4.1 In the Markets section of `docs/overview/user_guide/dataloader.md`, describe the statistic prefix, its lines
  and its counts, with a table of the statistics the bundled sources carry. In `docs/overview/user_guide/sources.md`
  and `docs/examples/sources/plot_custom_source.py`, say how a source names a count and a statistic market. Verify
  with `env -u ODDS_API_KEY DISABLE_MKDOCS_2_WARNING=true pdm run properdocs build --strict`.

## 5. Gate

- [x] 5.1 Run the full gate in order: formatting twice, `pdm run checks`, the strict docs build, then
  `env -u ODDS_API_KEY pdm run tests`, reading each verdict from the nox session summary lines on 3.12, 3.13 and 3.14.

## Workflow follow-up

- Archive the change, commit it, close #188 with a comment naming the commit, and run `pdm release`.
