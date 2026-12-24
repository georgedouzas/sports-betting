# Proposal

## Why

Three builders turn text into library objects: `build_dataloader` (source names into a `DataLoader`),
`build_extraction_settings` (text times into `extract_train_data` keyword arguments) and `build_bettor` (a model
expression into a bettor). They existed for the text surfaces. Since the command line was removed, the MCP server is
their only caller. A Python user constructs a `DataLoader`, a bettor and a `Timedelta` directly. The builders belong
to the surface that needs them, not to the domain packages.

## What Changes

- **BREAKING** `build_dataloader`, `STATS_SOURCES`, `ODDS_SOURCES` and `DEFAULT_KEY_ENV` leave `sportsbet.dataloaders`.
  `build_extraction_settings` leaves `sportsbet.dataloaders`. `build_bettor` leaves `sportsbet.evaluation`.
- `sportsbet.mcp` offers `build_dataloader`, `build_extraction_settings` and `build_bettor`, with unchanged signatures
  and behavior. One module, `src/sportsbet/mcp/_builders.py`, holds all three.
- The missing-key error of `build_dataloader` names the `odds_key_env` argument instead of the removed
  `--odds-key-env` flag.
- The builder tests move to `tests/mcp/test_builders.py`, which also covers the `build_dataloader` scenarios that lost
  their tests with the command line.

## Non-goals

- Changing any builder's signature, errors or result, or any MCP tool.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `dataloaders/data-extraction`: the three builder requirements move out.
- `evaluation/bettors`: the two `build_bettor` requirements move out.
- `interfaces/mcp-server`: gains the five builder requirements, under `sportsbet.mcp`.

## Impact

- Code: `src/sportsbet/dataloaders/_factory.py`, `src/sportsbet/dataloaders/_extraction.py` and
  `src/sportsbet/evaluation/_factory.py` merge into `src/sportsbet/mcp/_builders.py`. The package `__init__` exports follow.
- `core/_errors.py`'s `BuildError` example imports `build_dataloader` from `sportsbet.mcp`.
- Tests: `tests/evaluation/test_factory.py` becomes `tests/mcp/test_builders.py`.
- Users importing a builder from `sportsbet.dataloaders` or `sportsbet.evaluation` import it from `sportsbet.mcp`.
