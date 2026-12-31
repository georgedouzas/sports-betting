# Tasks

## 1. Source

- [x] 1.1 Write `tests/sources/odds/test_odds_relay.py` for every requirement of `sources/odds-relay`, on made-up
  payloads and on two matches of the vendor's published sample.
- [x] 1.2 Add `OddsRelayOddsSource` and its table of clubs, and export it from `sportsbet.sources`. Verify the tests of
  1.1 pass.

## 2. MCP server

- [x] 2.1 Build the source as `odds_relay`, add `odds_bookmakers` to the data tools and extend the parity test to the
  source. Verify `tests/mcp` passes.

## 3. Documentation

- [x] 3.1 Describe the source in the user guide and the agents page, and add `docs/examples/sources/plot_odds_relay.py`.
  Verify the strict docs build with no key set.

## 4. Gate

- [x] 4.1 Run formatting, `pdm run checks`, the strict docs build and `env -u ODDSRELAY_KEY pdm run tests`.
