# Proposal

## Why

The statistics sources write their form features on the `preplay` row of a match alone, so the `inplay` and `postplay`
rows of the same match read as missing. In the football-data frame `get_data().isna().mean()` reports about 67% missing
for every feature while only about 2% of matches lack form. A missing value on a later row is ambiguous, since it can
mean the value did not change or that it was not known. A feature that does change in a game has no place in that
layout.

## What Changes

- A statistics source writes each feature on every row of a match, with the value it has at that moment. The
  football-data, NBA, EuroLeague and sample sources repeat the pre-play form on the `inplay` and `postplay` rows, since
  their feeds do not update it during a game.
- A missing feature then means only that the value was not known at that moment.
- The dataloader takes a fixed feature from the first moment of a match that carries it. It reads the first column in
  pivot order today, which is the 45' snapshot, so a match without an in-play row would lose its form once the features
  repeat. The sample England season shows it, the share of matches without form rising from 2.6% to 13.2% when 50
  in-play rows are left out.
- The training and fixtures data keep the same columns and values. A repeated value is still constant within a match,
  so the feature stays fixed and keeps its bare name.
- The bundled England and Spain 2024 statistics files are rewritten with the features on every row.

## Capabilities

### New Capabilities

### Modified Capabilities

- `sources/football-data`: the `inplay` and `postplay` rows carry the form features of the match.
- `sources/nba`: the `postplay` row carries the form features of the game.
- `sources/euroleague`: the `postplay` row carries the form features of the game.
- `sources/sample`: the `inplay` and `postplay` rows carry the league points averages.
- `dataloaders/data-extraction`: a fixed feature takes its value from the first moment of the match that carries it.

## Impact

- `src/sportsbet/sources/_common/_football_data.py`, `_build_snapshots`.
- `src/sportsbet/sources/_common/_basketball.py`, `_build_snapshots`.
- `src/sportsbet/dataloaders/_dataloader.py`, `_pivot_features`.
- `src/sportsbet/sources/data/England_1_2024_stats.csv.gz` and `Spain_1_2024_stats.csv.gz`.
- The tests of the football-data, basketball, NBA, EuroLeague and sample sources and of the dataloader.
- `get_data()` returns the same rows with fewer missing values. `X` keeps its columns, and a match with no row at the
  first moment of a fixed feature keeps the feature instead of losing it.
- GitHub issue: #166.
