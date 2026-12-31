# Proposal

## Why

`build_dataloader` passes `odds_bookmakers` to `odds_relay` alone, so with `odds='odds_api'` or `odds='football_data'`
the argument is dropped without a word, and a caller who meant to narrow the bookmakers gets every one (#206).

## What Changes

- `build_dataloader` raises `BuildError` when `odds_bookmakers` is given and `odds` is not `odds_relay`. The MCP data
  tools reach the same error.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `interfaces/mcp-server`: the build errors include bookmakers given to a source that takes none.

## Impact

- `src/sportsbet/mcp/_builders.py`: one guard in `_build_odds_source`.
- `tests/mcp/test_builders.py`: one test.
