# Proposal

## Why

The library has one paid odds source, and no source of exchange prices. football-data.co.uk carries no lay price, so a
bet against a side cannot be backtested. OddsRelay (#142) keeps the closing prices of bookmakers and of three betting
exchanges, back and lay, for soccer.

## What Changes

- `OddsRelayOddsSource` prices the match result and the total of 2.5 goals of 22 divisions that football-data.co.uk
  covers. A played match is priced at the close, and a match still to come at its current price.
- The lay prices of `betfair_exchange`, `smarkets` and `matchbook` are providers of their own, named with `_lay`.
- The key goes in the `Authorization` header `download` takes since #186.
- The MCP server builds the source as `odds_relay`, and its data tools take `odds_bookmakers`.
- The user guide and an example describe the source, its dates and what it does not price.

Corners are not part of this change. Neither are an opening price and an in-play price, for the reasons the design
gives.

## Capabilities

### New Capabilities

- `sources/odds-relay`: the source, its items, its moments, its markets and its club names.

### Modified Capabilities

- `sources/source-contract`: the list of shipped sources.
- `interfaces/mcp-server`: the source's name and its settings.

## Impact

- `src/sportsbet/sources/_odds/_odds_relay.py`, `src/sportsbet/sources/_odds/_odds_relay_teams.py`,
  `src/sportsbet/mcp/_builders.py`, `src/sportsbet/mcp/_server.py`, and the tests of each.
- `docs/overview/user_guide/sources.md`, `docs/overview/user_guide/dataloader.md`, `docs/interfaces/agents.md` and
  `docs/examples/sources/plot_odds_relay.py`.
- No new dependency, and no change to an existing source.
