# Proposal

## Why

A check of every source on real data found that the last-three form counts unplayed matches. In the NBA 2025 season
the five postponed games shift `home_score_for_latest_avg` by up to 14.5 points, and a football-data team's second
upcoming fixture averages two matches instead of three. The same check found that the sources return `date` and
`event_time` in two forms each, and that the EuroLeague league value is spelled `'Euroleague'` while the class and the
competition spell it EuroLeague.

## What Changes

- A `_latest_avg` feature is the mean over the last three played matches before a match. An unplayed match, upcoming
  or postponed, takes no place in the window. This holds for football-data, NBA and EuroLeague.
- Every source returns `date` as a UTC timestamp. football-data, NBA and EuroLeague stop
  dropping the time zone.
- Every source returns `event_time` as whole minutes, an integer, as the item params name a moment. The sample sources
  stop returning a time delta, and their bundled files store the minutes.
- `BaseSource.get_data` validates the event and identity columns of the snapshots against a declared schema, so a
  source that returns another type fails at the boundary.
- **BREAKING** The EuroLeague league value is `'EuroLeague'` in `EuroLeagueStatsSource` and in the Odds API mapping. A
  `param_grid` that names `'Euroleague'` selects nothing.
- **BREAKING** A caller who compared `get_data()['date']` with a timestamp without a time zone, or read the sample
  `event_time` as a time delta, has to change that comparison.

## Capabilities

### New Capabilities

### Modified Capabilities

- `sources/source-contract`: the snapshot output names the types of `date` and `event_time`, and `get_data`
  validates them.
- `sources/football-data`: the kick-off instant keeps its time zone, and the last-three form counts played matches.
- `sources/nba`: the tip-off keeps its time zone, and the last-three form counts played games.
- `sources/euroleague`: the league is `EuroLeague`, the tip-off keeps its time zone, and the last-three form counts
  played games.
- `sources/odds-api`: the mapped basketball league is `EuroLeague`.
- `sources/sample`: `event_time` is whole minutes.

## Impact

- `src/sportsbet/sources/_base.py`, `get_data` and a snapshot schema.
- `src/sportsbet/sources/_common/_football_data.py`, `_basketball.py` and `_sample.py`.
- `src/sportsbet/sources/_stats/_nba.py`, `_euroleague.py` and `src/sportsbet/sources/_odds/_odds_api.py`.
- `src/sportsbet/sources/data/*.csv.gz`, the four bundled files.
- The source tests, `tests/conftest.py`, the docs pages naming `Euroleague`, and the EuroLeague example.
- The dataloader keeps normalizing the two columns, so its output does not change.
- GitHub issue: #167.
