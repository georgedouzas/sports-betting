# Tasks

## 1. Period names

- [x] 1.1 In `core/_markets.py`, rename the periods in `MARKET_PERIODS`, `PERIOD_PARTS` and the second-half derivation
  to `first_half`, `second_half`, `first_quarter` … `fourth_quarter`, `first_period` … `third_period`, `overtime`,
  exported for the sources; update the doctests. Verify: `tests/core/test_markets.py` passes with the new names
- [x] 1.2 Build the basketball score columns from those names in `_basketball.py`, `_nba.py` and `_euroleague.py`, and
  map the Odds API suffixes `_q1`–`_q3`, `_h1`, `_h2` to them in `_odds_api.py`. Verify: the NBA, EuroLeague and Odds
  API tests pass and assert `home_score_first_quarter`, `home_score_overtime`, `moneyline_home_first_quarter`
- [x] 1.3 Rename the period markets in the dataloader, bettor and backtest tests and in `docs/overview/user_guide`.
  Verify: `grep -rE "_(1h|2h|[1-4]q|[1-3]p|ot)\b"` over `src`, `tests` and `docs` finds nothing

## 2. Feature names

- [x] 2.1 In `_football_data.py`, name the form features `league_points`, `adj_league_points`, `score_for`,
  `score_against`, `adj_score_for`, `adj_score_against`. Verify: the football-data form tests assert
  `home_league_points_avg` and `home_adj_score_for_avg`
- [x] 2.2 In `_basketball.py`, name them `score_for`, `score_against`, `wins`. Verify: the NBA and EuroLeague tests
  assert `home_score_for_avg`
- [x] 2.3 Rename the features in `tests/conftest.py`, the evaluation tests, the docs pages and the source examples.
  Verify: `grep -rE "points_avg|points_for|goals_for|goals_against|adj_points"` over `src`, `tests` and `docs` finds
  only `league_points` names

## 3. Half-time score in one place

- [x] 3.1 Stop writing `home_score_1h` and `away_score_1h` on the football-data post-play row; keep the 45-minute
  in-play row. Verify: a test asserts the post-play row has `home_score_regulation` and no `home_score_first_half`
- [x] 3.2 In `DataLoader._settle_markets`, read a period the post-play row lacks from the in-play row at its end, using
  a sport-keyed mapping `{'soccer': {'first_half': 45}}`. Verify: a dataloader test with a match 0–2 at 45 minutes and
  1–3 at full time settles `moneyline_away_first_half` as won and `total_over_second_half` from regulation less half
- [x] 3.3 Rewrite the bundled sample CSV files in `sources/data/` with `home_league_points_avg` and
  `away_league_points_avg`, and without the post-play first-half columns. Verify: a test checks the sample statistics
  columns and that a first-half market still settles on the sample data

## 4. Whole-match post-play score

- [x] 4.1 Add a test per source pinning the post-play `home_score` as the whole match: an NBA game won in overtime has
  `home_score` equal to its quarters plus overtime, and a football-data match has `home_score` equal to
  `home_score_regulation`. Verify: the tests pass

## 5. Gate

- [x] 5.1 Run the formatting session twice, `pdm run checks`, the strict docs build and `env -u ODDS_API_KEY pdm run
  tests`, all passing
- [x] 5.2 Check the old names are gone outside the archive and the changelog: the greps of 1.3 and 2.3 find nothing

## Workflow follow-up

- Archive `fix-football-data-form` before this change.
- Add the old-to-new name table to the changelog of the release.
