# Tasks

## 1. Source contract

- [x] 1.1 In `src/sportsbet/sources/_base.py`, add the module functions `_check_param_grid` and `_match_params`. Add
  the concrete `BaseSource.get_items(*, param_grid=None)` and `get_data(*, items=None)`, and the abstract
  `_get_items(param_grid)` and `_get_data(items)`. Remove the subclass `get_items`, `schedule` and `needs_schedule`.
  Update the three class doctests. Verify with the doctests of `_base.py`.
- [x] 1.2 In `tests/sources/test_base.py`, add tests for:
  - selecting by a dict;
  - a union of dicts;
  - a key the items lack;
  - a non-list value raising `TypeError`;
  - `get_data()` returning every item;
  - positional arguments raising `TypeError`;
  - `_get_data` being required.

  Verify: `pytest tests/sources/test_base.py` passes.

## 2. Catalogue sources

- [x] 2.1 Rename `get_items` to `_get_items(param_grid)` and `get_data` to `_get_data(items)` in the sample,
  football-data, NBA and EuroLeague sources (`_stats`, `_odds` and `_common`). Update their doctests to the keyword
  calls. Verify with the doctests of `src/sportsbet/sources`.
- [x] 2.2 Update the tests of those sources to `get_items(param_grid=...)`, `get_data(items=...)` and
  `get_data(items=[])`. Verify: `pytest tests/sources/stats tests/sources/common tests/sources/odds/test_football_data.py`
  passes.

## 3. OddsApi

- [x] 3.1 In `src/sportsbet/sources/_odds/_odds_api.py`:
  - remove `moments`, `MOMENTS`, `_list_moments` and `needs_schedule`;
  - implement `_get_items(param_grid)`: the required season keys, the `date` values, the moments with the `preplay` 0
    default and the `ValueError` cases, `date` in the historical params, and live items without dates;
  - rename `get_data` to `_get_data`;
  - update the class doctest to a grid.

  Verify with the doctest of the module.
- [x] 3.2 In `tests/sources/odds/test_odds_api.py`, replace the schedule-based tests with grid-based ones. Cover:
  - no grid, and a missing season key, raising before any request;
  - no dates giving the live item alone;
  - the closing price by default;
  - moments from a list of dicts;
  - `preplay` at 45, and `postplay`, raising;
  - shared kick-offs sharing an item;
  - an unmapped season giving no item;
  - `date` in the params.

  Verify: `pytest tests/sources/odds/test_odds_api.py` passes.

## 4. DataLoader

- [x] 4.1 In `src/sportsbet/dataloaders/_dataloader.py`, rewrite `_download` to:
  1. take the seasons from `stats.get_items()` and `param_grid`, keeping `_select_seasons` and
     `_select_latest_seasons`;
  2. intersect them with `odds.get_items(param_grid=season_grid)`;
  3. download the statistics with `get_items(param_grid=season_grid)`;
  4. build the odds grid from the kick-off dates and the non-`postplay` moments of each season.

  Remove `_select_items`. Verify: `pytest tests/dataloaders` passes.
- [x] 4.2 Convert the test sources in `tests/__init__.py` and `tests/dataloaders/conftest.py` to `_get_items` and
  `_get_data`. `_FrameOdds` builds its items from the grid's dates instead of a schedule. Add the tests:
  - "Odds priced at the moments of the statistics": a grid holding the kick-off dates and the `preplay` 0 and
    `inplay` 45 moments, with no `postplay`;
  - "A source holding its own items ignores the dates".

  Verify: `pytest tests/dataloaders` passes.

## 5. MCP

- [x] 5.1 Remove `odds_moments` from `src/sportsbet/mcp/_builders.py` and `_server.py`, together with `_parse_moments`
  and its build error. Update `tests/mcp/test_builders.py` and the parity test in `tests/mcp/test_server.py`, removing
  `moments` from `ODDS_RENAMED`. Verify: `pytest tests/mcp` passes.

## 6. Documentation

- [x] 6.1 Update the user guides:
  - `docs/overview/user_guide/sources.md`: selection by `param_grid`, `get_data()` meaning every item, and the
    `_get_items` and `_get_data` contract for custom sources;
  - `docs/overview/user_guide/dataloader.md` and `docs/practice/betting_moment.md`: OddsApi moments from the
    statistics or the grid, and no `moments=`.

  Verify: `properdocs build --strict` passes.
- [x] 6.2 Update the examples under `docs/examples/sources`:
  - `plot_custom_source.py` implements `_get_items` and `_get_data`;
  - `plot_odds_api.py` selects with a grid of dates and moments;
  - the others call `get_items(param_grid=...)` and `get_data(items=...)`.

  Verify: `properdocs build --strict` passes and no example warns.

## 7. Verification

- [x] 7.1 Look for leftovers: `rg "needs_schedule|schedule=|moments=|odds_moments|get_data\(\[|def get_items|def get_data"
  src tests docs` finds no use of the old contract. `uvx vulture src tests docs --min-confidence 60` reports no new
  dead code.
- [x] 7.2 Run the full gate. The formatting session, `pdm run checks`, the strict docs build and `pdm run tests` all
  pass, and coverage of `_base.py` and `_odds_api.py` does not drop.

## Workflow follow-up

- Sync the specs, archive the change and commit when the user asks.
