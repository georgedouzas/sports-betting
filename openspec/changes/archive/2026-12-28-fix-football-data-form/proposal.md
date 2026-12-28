# Proposal

## Why

The football-data form features are wrong wherever the feed leaves a number out. A missing integer becomes the `-1`
played/not-played marker, and the form features count that marker as a real value. In leagues without match statistics,
Argentina for one, every `adj_goals_for` is the goals minus 1.18 and `adj_points` repeats `points`. Upcoming matches
count as 1-point draws with -1 goals, so a team with two upcoming matches carries a made-up result into the second.

## What Changes

- A statistic the feed leaves out counts as missing in the form features, so the adjusted goals of a match without
  shots, shots on target, corners or cards are missing, and its adjusted points are missing too.
- An unplayed match, an upcoming fixture or a season match without a full-time score, counts in no form feature, so it
  adds neither points nor goals to the matches after it.
- A form feature whose earlier matches all lack the number stays missing.

## Capabilities

### New Capabilities

### Modified Capabilities

- `sources/football-data`: the form features count only played matches and the numbers the feed carries.

## Impact

- `src/sportsbet/sources/_common/_football_data.py`, `_extract_features`.
- `tests/sources/common/test_football_data.py`, with a season without match statistics and a team with two upcoming
  fixtures.
- Values change for every league or season without match statistics, and for upcoming matches after another upcoming
  match of the same team. No column is added or removed.
- GitHub issue: #164.
