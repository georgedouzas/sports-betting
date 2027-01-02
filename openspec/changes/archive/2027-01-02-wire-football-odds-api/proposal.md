# Proposal

## Why

`FootballOddsApiOddsSource` (#210) is reachable from Python alone, while every source must be reachable from the MCP
server too, with the same settings. Its `providers` setting is what `OddsRelayOddsSource` calls `bookmakers`, so the
MCP server's `odds_bookmakers` could not serve both.

## What Changes

- **BREAKING** for the unreleased source only: `providers` becomes `bookmakers`.
- `build_dataloader` and the data tools take `odds='football_odds_api'`, with `odds_bookmakers`, `odds_markets`, and
  two new arguments, `odds_opening` and `odds_request_interval`.
- `build_dataloader` refuses any `odds_` setting the named source does not take, through one table of the sources that
  take each setting.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/football-odds-api`: the bookmakers setting is named `bookmakers`.
- `interfaces/mcp-server`: the source is reachable by name, with its settings, and unused settings are refused.

## Impact

- `src/sportsbet/sources/_odds/_football_odds_api.py`, `src/sportsbet/mcp/_builders.py`, `src/sportsbet/mcp/_server.py`.
- The source, builder and server tests, the sources guide and the agents guide.
