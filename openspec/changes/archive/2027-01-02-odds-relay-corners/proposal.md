# Proposal

## Why

The dataloader settles markets on corners and `FootballDataStatsSource` carries the corners of each match, but no
bundled odds source prices them. OddsRelay has the total of corners, closing and current, back and lay (#142).

## What Changes

- `OddsRelayOddsSource` takes `corners_over_under` in `markets` and gives it as `corners_total_over_regulation`,
  `corners_total_under_regulation` and `corners_total_line_regulation`.
- A provider prices many corner lines for one match, and a row holds one. The source keeps the main line, the one whose
  two prices are closest, as `FootballOddsApiOddsSource` does for its totals.
- The default markets stay `h2h` and `over_under`, so an existing extraction keeps its columns.
- Corners of a half are not priced, since the statistics carry the corners of the full match alone.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/odds-relay`: the source prices the total of corners when asked.

## Impact

- `src/sportsbet/sources/_odds/_odds_relay.py`: the corners market and its main line.
- The source tests, the sources guide and the dataloader guide.
