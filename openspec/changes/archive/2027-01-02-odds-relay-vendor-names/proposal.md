# Proposal

## Why

`OddsRelayOddsSource` renames the clubs of the vendor's archive to the spellings of football-data.co.uk through a
273-line table, because the archive spells some clubs two or three ways in a season. `resolve_odds` now pairs team
names through their fixtures for every source (#205), so the table serves no pairing the resolver does not, ties the
source to one statistics source, and needs a new entry for every new spelling.

## What Changes

- The source drops its club table and names each club as the vendor does.
- A match listed twice keeps one row per provider only when it is listed under the same names.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/odds-relay`: the source no longer renames clubs, and a match listed under two spellings is two rows.

## Impact

- `src/sportsbet/sources/_odds/_odds_relay.py`: the table import and `_map_team` go.
- `src/sportsbet/sources/_odds/_odds_relay_teams.py`: removed.
- The source tests and the sources guide.
