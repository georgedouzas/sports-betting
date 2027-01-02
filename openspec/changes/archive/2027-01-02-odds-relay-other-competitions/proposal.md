# Proposal

## Why

Extracting the 2027 season of the Premier League with `OddsRelayOddsSource` and its default settings raises a
`SchemaError` from `check_snapshot_unique`. The vendor answers a league name with every competition whose name starts
with it, so the closing prices of `soccer_premier_league` also hold under-21, cup and women's matches. `resolve_odds`
pairs some of those teams with senior clubs, so a senior match gets the odds of a youth match. Where the senior match is
priced too, the match has two rows and the extraction raises. Where it is not, the wrong odds are kept in silence.

A match the vendor lists twice, as `Sunderland AFC` at 16:30 and as `Sunderland` at 16:31, raises the same error, since
both rows resolve to one match.

## What Changes

- `OddsRelayOddsSource` leaves out the closing prices of a competition its season does not map to.
- `resolve_odds` keeps one row per match, provider and moment, the one listed nearest to the kick-off.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/odds-relay`: the source leaves out other competitions.
- `sources/team-reconciliation`: odds rows that resolve to the same match leave one row.

## Impact

- `src/sportsbet/sources/_odds/_odds_relay.py`: `_get_data` filters the closing events by their competition.
- `src/sportsbet/sources/_resolver.py`: `resolve_odds` drops the duplicates of a resolved match.
- The tests of both, the sources guide and the dataloader guide.
