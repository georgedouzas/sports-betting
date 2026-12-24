## 1. Move the builders

- [x] 1.1 Merge `dataloaders/_factory.py`, `dataloaders/_extraction.py` and `evaluation/_factory.py` into `mcp/_builders.py`, updating relative imports and docstring examples
- [x] 1.2 Export `build_dataloader`, `build_extraction_settings` and `build_bettor` from `sportsbet.mcp`, and drop the builders and their constants from `sportsbet.dataloaders` and `sportsbet.evaluation`
- [x] 1.3 Point `mcp/_server.py`, `core/_errors.py`'s example and the test monkeypatches at the new modules

## 2. Tests and docs

- [x] 2.1 Move `tests/evaluation/test_factory.py` to `tests/mcp/test_builders.py`, import from `sportsbet.mcp`, and test the `build_dataloader` scenarios and the missing-key message
- [x] 2.2 Search the docs and README for the old import paths and update them

## 3. Gate

- [x] 3.1 Run formatting, checks, the strict docs build and the tests on every supported Python
