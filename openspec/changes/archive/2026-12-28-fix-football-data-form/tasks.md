# Tasks

## 1. Tests first

- [x] 1.1 Add a test to `tests/sources/common/test_football_data.py` serving a season file with goals but no shots,
  shots on target, corners or cards, asserting a team's second match has its `goals_for` average and a missing
  `adj_goals_for` and `adj_points` average; confirm it fails on the current code
- [x] 1.2 Add a test serving a season where a team won its only played match plus a fixtures file with two upcoming
  matches of that team, asserting both carry a `points` average of 3 and the win's `goals_for`; confirm it fails

## 2. Fix the form features

- [x] 2.1 In `_extract_features`, read the `-1` marker of the goals and match statistics as missing before deriving
  anything, so adjusted goals are missing when a statistic is; verify with test 1.1
- [x] 2.2 Derive `points` and `adj_points` only where their inputs are present, leaving them missing otherwise, so an
  unplayed match adds nothing to the averages; verify with tests 1.1 and 1.2
- [x] 2.3 Keep the existing form tests passing (`first match has no form`, `form from the earlier match`, `adjusted
  goals count each statistic once`): `env -u ODDS_API_KEY pdm run tests`

## 3. Gate

- [x] 3.1 Run the formatting session twice, `pdm run checks`, the strict docs build and the tests, all passing
- [x] 3.2 Re-run the England and Argentina 2025 check: Argentina's `adj_goals_for` averages are missing and England's
  averages still match a hand computation
