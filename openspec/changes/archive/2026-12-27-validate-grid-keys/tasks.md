# Tasks

## 1. Core

- [x] 1.1 Add `GRID_KEYS = GROUPS_COLS + DATE_COLS + EVENT_COLS` to `src/sportsbet/core/_params.py` and export it from `core`
- [x] 1.2 Add `check_param_grid(param_grid, keys)` to `src/sportsbet/core/_utils.py`, with a doctest, raising `TypeError` for a wrong form and `ValueError` naming the unknown keys and the keys allowed; export it from `core`
- [x] 1.3 Add `tests/core/test_utils.py` covering a dictionary, a list, `None`, a wrong form, and unknown keys

## 2. Sources

- [x] 2.1 Replace `_check_param_grid` in `src/sportsbet/sources/_base.py` with `check_param_grid(param_grid, GRID_KEYS)`, and say in the `get_items` docstring which keys a grid may name
- [x] 2.2 Say in the docstring of each catalogue source (football-data stats and odds, NBA, EuroLeague, samples) that its items carry `league`, `division` and `year`, and check `OddsApi`'s docstring names its keys
- [x] 2.3 Add the unknown-key test to `tests/sources/test_base.py`

## 3. Dataloader

- [x] 3.1 Check `param_grid` with `check_param_grid(self.param_grid, GROUPS_COLS)` at the start of an extraction, before any download, and use the returned grids in `_select_seasons`
- [x] 3.2 Add a test to `tests/dataloaders/test_dataloader.py` that an unknown key raises `ValueError` and downloads nothing

## 4. Docs and gate

- [x] 4.1 List `GRID_KEYS` once in `docs/overview/user_guide/sources.md`, and say in `docs/overview/user_guide/dataloader.md` that a dataloader grid names the season keys
- [x] 4.2 Run the gate: formatting twice, checks, docs build, tests
