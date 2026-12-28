# Tasks

## 1. Form over played matches

- [x] 1.1 Add the NBA and EuroLeague tests of a team scoring 100, 110 and 120 with a postponed game between the second
  and the third, and the football-data test of a team scoring 1, 2 and 3 with two upcoming fixtures. Verify: they
  fail before the change, the window averaging two matches
- [x] 1.2 Add `sources/_common/_form.py` with `_average_form`, averaging over played rows and giving an unplayed row
  the form of the team's last played row. The helper is private, so its tests go through the public football-data
  source. Verify: a fixture after three played matches without statistics has no adjusted last-three form
- [x] 1.3 Call `_average_form` from `_football_data._extract_features` and `_basketball._build_form`, removing their own
  windows. Verify: the tests of 1.1 pass, and the recomputation of every `_avg` and `_latest_avg` from the results
  matches for football-data England and Argentina 2025, NBA 2025 and EuroLeague 2025

## 2. One date and time type

- [x] 2.1 Add the snapshot schema to `_base.py` and validate in `get_data`, with tests of a date without a time zone
  and of a time delta `event_time`. Verify: both raise `pandera.errors.SchemaError`, and an empty frame passes
- [x] 2.2 Keep the UTC time zone in `_football_data._convert_date`, `_nba` and `_euroleague`, and update their tests
  and the doctests that print a date. Verify: the source tests pass, and the kick-off tests compare against UTC
  timestamps
- [x] 2.3 Rewrite the four bundled files with `event_time` in minutes and a zero modification time, and stop parsing a
  time delta in `_common/_sample.py`. Verify: a sample test asserts the in-play `event_time` is 45, and the
  dataloader's `X` and `Y` from the sample sources are unchanged

## 3. EuroLeague name

- [x] 3.1 Rename the league value to `'EuroLeague'` in `_euroleague.py` and `_odds_api.py`, `tests/conftest.py`, the
  resolver and EuroLeague tests, `plot_euroleague.py` and `dataloader.md`. Verify: `grep -rn "Euroleague" src tests
  docs` finds nothing

## 4. Documentation and gate

- [x] 4.1 State the snapshot types in the source-writing section of `docs/overview/user_guide/sources.md`, and add a
  changelog-ready summary of the two breaking changes to the commit message. Verify: the strict documentation build
  runs the page
- [x] 4.2 Run the gate in order, formatting twice, checks, the strict documentation build without `ODDS_API_KEY`, then
  the tests. Verify: every nox session summary line reports success
