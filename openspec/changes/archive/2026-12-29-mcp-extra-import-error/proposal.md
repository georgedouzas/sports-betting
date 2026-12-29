# Proposal

## Why

A plain `pip install sports-betting` installs the `sportsbet-mcp` command without the `mcp` package, and running it
fails with a bare `ModuleNotFoundError: No module named 'mcp'` that never says what to install (#174).

## What Changes

- Importing `sportsbet.mcp` without the `mcp` package raises an `ImportError` whose message names
  `pip install 'sports-betting[mcp]'`. The `sportsbet-mcp` command reports the same message.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `interfaces/mcp-server`: the entry point says which extra to install when it is missing.

## Impact

- `src/sportsbet/mcp/__init__.py` and a test in `tests/mcp/`.
