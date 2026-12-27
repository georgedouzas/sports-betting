# Proposal

## Why

Nothing tells a caller which keys a `param_grid` may name, and a mistyped key goes unnoticed. A source ignores any key
its items' `params` lack, so `get_items(param_grid={'leauge': ['Spain']})` returns every item. The `DataLoader` reads
the same grid by indexing each key, so there the typo raises a bare `KeyError` instead. One list of the keys a grid may
name, checked in one place, makes both fail the same way and tells the caller what to write.

## What Changes

- `core` names the keys a grid may name, `GRID_KEYS`: the season keys `league`, `division` and `year`, then `date`,
  `event_status` and `event_time`. These are column names the snapshots already use.
- `core` gains `check_param_grid(param_grid, keys)`, which returns the grid as a list of dictionaries. It raises
  `TypeError` for a grid of another form, as `get_items` does today. It raises `ValueError` for a key outside `keys`,
  naming the key and the keys allowed.
- **BREAKING** `BaseSource.get_items` checks its grid against `GRID_KEYS`. A key outside them raises `ValueError`
  instead of selecting every item. A key in `GRID_KEYS` that an item's `params` lack still does not constrain it, so
  the dataloader can still give one odds grid to every odds source.
- `DataLoader` checks its `param_grid` against the season keys when it extracts. A key outside them raises `ValueError`
  naming the keys allowed, instead of `KeyError`.
- The sources guide lists `GRID_KEYS` once. Each source's docstring says which keys its items carry.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/source-contract`: item selection by `param_grid` rejects a key outside the grid keys.
- `dataloaders/data-extraction`: the selection of training seasons rejects a key outside the season keys.

## Impact

- Code: `src/sportsbet/core/_params.py` and `_utils.py`, the `core` exports, `src/sportsbet/sources/_base.py`, and
  `src/sportsbet/dataloaders/_dataloader.py`.
- Docstrings of the catalogue sources and `OddsApi`.
- Docs: `docs/overview/user_guide/sources.md` and `docs/overview/user_guide/dataloader.md`.
- Tests: `tests/core/test_utils.py`, `tests/sources/test_base.py` and `tests/dataloaders/test_dataloader.py`.
- API: a grid that names an unknown key now raises `ValueError`, from a source and from the dataloader alike. The MCP
  server builds its grids from `league`, `division` and `year` only, so it is unaffected.
