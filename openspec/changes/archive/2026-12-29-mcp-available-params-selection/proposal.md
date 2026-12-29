# Proposal

## Why

The MCP tool `available_params` takes `leagues`, `divisions` and `years` and ignores them, so an agent asking what it
can select for England gets every league the source publishes (#175).

## What Changes

- `available_params` returns only the params that match its `leagues`, `divisions` and `years`, and every param when
  they are left out.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `interfaces/mcp-server`: `available_params` honours the selection arguments.

## Impact

- `src/sportsbet/mcp/_server.py` and `tests/mcp/test_server.py`.
