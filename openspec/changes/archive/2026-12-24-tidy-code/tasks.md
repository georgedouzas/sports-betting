# Tasks

Each group ends green on formatting, checks, the strict docs build and the tests on every supported Python, read from
the nox session summary lines. Apply this change before `generalize-markets`.

## 1. Constitution

- [x] 1.1 Amend the builder rule. A builder that turns text into library objects lives in the surface that receives the
  text. Amend the Surface rule so that a surface package may re-export those builders beside its entry point. Add
  `build_extraction_settings` to the Project Profile's builders. Write a Sync Impact entry, bump the version and update
  `openspec/config.yaml`. Check that `grep -n "A builder MUST live in the package"` finds nothing.
- [x] 1.2 Rewrite every example that names removed things with current names: venues, `place_bet`, `sportsbet.cli`,
  `sportsbet.datasets`, `SoccerDataLoader`, `sources._factory` and `build_source`. Check by grepping the constitution
  for each of them.

## 2. Dead code

- [x] 2.1 Remove `allow_fixed` from `_derive_metadata` and the fixed-odds branches of `_pivot_odds`, and build each
  derived schema once. Check that the dataloader tests pass unchanged.
- [x] 2.2 Remove `odds_type` from the MCP tool `extract_exploration_data`, and the filter that dropped it. Test the "No
  odds type" scenario and check that the parity test passes.
- [x] 2.3 Remove `test_no_tool_places_bets`, the body of the abstract `compute_stakes`, and the `tests/fixtures`
  excludes in `pyproject.toml`. Check that the tests and `pdm run checks` pass. The `_catalogue` patch of the
  football-data test fixtures stays: `list_required_items` reads `_catalogue` through `getattr`, and the tests fail
  without it.

## 3. Duplication

- [x] 3.1 Add `COLUMN_SEPARATOR` to `core`. Use it in `dataloaders`, `evaluation` and the football-data source wherever
  `'__'` builds or splits a column. Rename the Odds API's item-key `DELIMITER` to `KEY_SEPARATOR`. Check that
  `grep -rn "'__'" src` finds only the definition.
- [x] 3.2 Merge `_build_feature_column` and `_build_target_column`, define `ROLLING_GAMES` once, and have the MCP server
  call `build_extraction_settings` directly. Check that the tests pass.
- [x] 3.3 Delete the four fixtures `tests/sources/conftest.py` redefines, and keep one copy of the fifteen tests the two
  football-data test files share. Check that the test count falls by exactly the removed duplicates.

## 4. Test rules

- [x] 4.1 Rename every test that doesn't follow `test_<function>_<behavior>`. Check with a script that lists each test
  name whose second token isn't a function or class of the module the file tests.
- [x] 4.2 Move `tests/sources/test_base.py`'s `DataLoader` and `sources_` tests into the dataloader test files, and the
  `backtest` test from `tests/evaluation/test_rules.py` into `test_model_selection.py`.
- [x] 4.3 Move the fixtures defined in test files into the nearest `conftest.py`, and the shared test data
  (`SnapshotsDataLoader`, `MARKETS`, `BASKETBALL_GAMES`) into `tests/__init__.py`. Delete the two empty `test_sample.py`
  files.

## 5. Names

- [x] 5.1 Rename `_preprocess_data`, `_process_training`, `_process_fixtures`, `_sharpe_ratio` and `_finalize` for what
  they do, following the constitution's verb rules. Check that the tests pass.

## Workflow follow-up

- Archive the change and sync its specs, then commit.
