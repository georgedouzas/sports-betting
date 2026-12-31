# Proposal

## Why

`build_dataloader` builds `FootballDataOddsSource()` with no settings, so with `odds='football_data'` the arguments
`odds_markets` and `odds_regions` are dropped without a word, and a caller who meant to narrow the markets or the
regions gets everything the feed carries (#207). #206 closes the same gap for `odds_bookmakers`.

## What Changes

- `build_dataloader` raises `BuildError` when `odds_markets` or `odds_regions` is given and the odds source takes no
  settings, naming the source and the arguments. The MCP data tools reach the same error.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `interfaces/mcp-server`: the build errors include markets or regions given to a source that takes none.

## Impact

- `src/sportsbet/mcp/_builders.py`: one guard in `_build_odds_source`.
- `tests/mcp/test_builders.py`: one parametrized test.
- A call that passes either argument with `football_data` now raises instead of building.
