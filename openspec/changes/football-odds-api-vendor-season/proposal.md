# Proposal

## Why

`FootballOddsApiOddsSource` guesses the season of a match from its kick-off month, so a match played in July under the
season before lands in the wrong one (#212). Every match in the vendor's `/fixtures` carries `season`, the year the
season starts in.

## What Changes

- The year of a match is its `season`, plus one outside the calendar-year leagues, since a season is named by the year
  it ends in.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/football-odds-api`: "Season items" reads the year from the vendor's `season`.

## Impact

- `src/sportsbet/sources/_odds/_football_odds_api.py`: `_derive_year` reads `season`, and `SEASON_START_MONTH` goes.
- `tests/sources/odds/test_football_odds_api.py`: the payloads carry `season`, and a July match tests it.
