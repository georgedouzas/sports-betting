# Proposal

## Why

The removal of the execution layer and the command line, and the builders' move into the MCP server, left dead code,
duplication and rules that no longer match the code behind them. A survey of the code found no unreferenced function.
It did find dead branches, dead parameters, duplicated helpers and fixtures, tests that break the constitution's test
rules, and constitution rules and examples that contradict the current layout.

## What Changes

- **Constitution:** amend the rules that the builders' move contradicts.
  - A builder that turns text into library objects lives in the surface that receives the text.
  - A surface package may re-export those builders beside its entry point.
  - The Project Profile lists `build_extraction_settings` among the builders.
  - Every example that names removed things is rewritten with current names: venues, `place_bet`, `sportsbet.cli`,
    `sportsbet.datasets`, `SoccerDataLoader`, `sources._factory` and `build_source`.
- **BREAKING** The MCP tool `extract_exploration_data` no longer takes `odds_type`, which it ignored.
- **Dead code:**
  - Odds metadata is always built with `allow_fixed=False`, so the flag and the fixed-odds branches of the odds pivot go.
  - The derived schemas are built once rather than twice.
  - `test_no_tool_places_bets` guards against a layer that is gone, and is removed.
  - The abstract `compute_stakes` loses its unreachable body.
  - `pyproject.toml` stops excluding `tests/fixtures`, which does not exist.
- **Duplication:**
  - The column separator `__` becomes one `COLUMN_SEPARATOR` in `core`, used wherever columns are built or split.
    The Odds API's item-key separator is renamed `KEY_SEPARATOR`.
  - `_build_feature_column` and `_build_target_column`, which are identical, merge into one.
  - `tests/sources/conftest.py` stops redefining the four fixtures `tests/conftest.py` already provides.
  - The football-data statistics and odds tests stop repeating each other's fifteen shared tests.
  - `ROLLING_GAMES` is defined once.
  - The MCP server calls `build_extraction_settings` directly instead of through a forwarding helper.
- **Test rules:**
  - Every test is named `test_<function>_<behavior>`. About 146 tests are sentence-named or abbreviated.
  - The three tests that live in the wrong file move to the file of the module they exercise.
  - Fixtures defined in test files move to the nearest `conftest.py`.
  - Shared test data moves from `tests/conftest.py` to `tests/__init__.py`.
  - The two sample test files, which hold only a docstring, go.
- **Names:** `_preprocess_data`, `_process_training` and `_process_fixtures` (empty verbs), `_sharpe_ratio` (a noun for
  a function) and `_finalize` (vague) are renamed for what they do.

## Non-goals

- Changing behavior beyond the removed `odds_type` argument.
- Moving the `core` names that only one package uses today. The constitution keeps shared primitives in `core`.
- The market and outcome rework, which is `generalize-markets`. Apply this change first: it touches the same modules
  and is smaller, so the larger change starts from a clean base.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `interfaces/mcp-server`: `extract_exploration_data` no longer takes `odds_type`.

## Impact

- Code:
  - `dataloaders/_base.py`, `evaluation/_base.py`, `evaluation/_model_selection.py` and `evaluation/_rules.py`
  - `sources/_common/_football_data.py`, `sources/_common/_basketball.py` and `sources/_odds/_odds_api.py`
  - `mcp/_server.py` and `core`
- Tests: renames and moves across `tests/`, with the test count unchanged except for the removed duplicates.
- Constitution: an amendment with its Sync Impact entry and version bump.
- Users: an MCP client that passed `odds_type` to `extract_exploration_data` gets a schema error instead of a silently
  ignored argument.
