# Proposal

## Why

Selecting data differs from source to source today. Every source but one lists its items with `get_items()`, but the
caller has to filter them by hand. `OddsApi` alone takes a whole match frame (`schedule`), raised by a flag
(`needs_schedule`), and reads only the kick-off instants and the moments out of it. It also takes a third way to say
which moments to price (`moments=`). The `DataLoader` holds the only grid filter. One rule should select the data of
every source, the rule `DataLoader.param_grid` already follows.

## What Changes

- **BREAKING** `BaseSource` defines the public interface for every source:
  - `get_items(*, param_grid=None)` returns the items whose `params` match the grid, or every item without one.
  - `get_data(*, items=None)` returns the long snapshots of the items, or of every item when `items` is `None`.
  - Both arguments are keyword-only. A grid is a dict or a list of dicts with list values, like `DataLoader.param_grid`.
    A key an item's `params` lack does not constrain that item.
- **BREAKING** A source implements `_get_items(param_grid)` and `_get_data(items)` instead of the public methods.
  Custom sources rename their `get_items` to `_get_items` and their `get_data` to `_get_data`.
- **BREAKING** `get_items` leaves `BaseStatsSource` and `BaseOddsSource` and becomes one method of `BaseSource`. The
  `schedule` argument and the `needs_schedule` attribute are removed.
- **BREAKING** `OddsApi` is selected by the grid alone:
  - Every grid must name `league`, `division` and `year`, since the vendor publishes no catalogue of seasons. A grid
    that does not raises `ValueError`.
  - The grid's `date` values are the kick-off instants to price. A historical item's `params` carry its `date`.
    Without `date` only the live items are given.
  - The grid's `event_status` and `event_time` values are the moments to price. Without them, the source prices the
    closing price, `preplay` at 0. A moment at `postplay`, or `preplay` at a minute other than 0, raises `ValueError`.
  - The `moments` constructor argument is removed.
- `DataLoader` selects each source's items through `get_items(param_grid=...)`. It passes an odds source the kick-off
  dates and the statistics' moments of each selected season. It keeps choosing the seasons, and each league's latest
  season for fixtures.
- **BREAKING** The MCP tools and `build_dataloader` lose `odds_moments`. The moments come from the statistics, as the
  dataloader passes them.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/source-contract`:
  - the public `get_items(*, param_grid=None)` and `get_data(*, items=None)` on `BaseSource`;
  - the abstract `_get_items` and `_get_data`;
  - selection by grid;
  - all items by default;
  - "Schedule need" removed.
- `sources/odds-api`:
  - selection by grid with `league`, `division`, `year`, `date`, `event_status` and `event_time`;
  - no `moments` argument;
  - "Schedule required" replaced by "Selection required" and "Live odds only without dates";
  - "Priced moments" replaced by "Moments selected by the grid".
- `sources/sample`, `sources/nba`, `sources/euroleague`: the empty-data scenarios call `get_data(items=[])`.
- `dataloaders/data-extraction`: the dataloader selects the odds of each season by its kick-off dates and moments.
- `interfaces/mcp-server`: `odds_moments` removed from the data selection arguments, the parity list and the build
  errors.

## Impact

- **Code:**
  - `src/sportsbet/sources/_base.py`;
  - the seven sources under `src/sportsbet/sources/_stats`, `_odds` and `_common`;
  - `src/sportsbet/dataloaders/_dataloader.py`;
  - `src/sportsbet/mcp/_builders.py` and `_server.py`.
- **Tests:** the source, dataloader and MCP tests, including the custom sources defined in `tests/__init__.py` and
  `tests/dataloaders/conftest.py`.
- **Docs:**
  - `docs/overview/user_guide/sources.md` and `dataloader.md`;
  - `docs/practice/betting_moment.md`;
  - the source examples under `docs/examples/sources`, including `plot_custom_source.py` and `plot_odds_api.py`.
- **Users:** a custom source renames its two methods. Callers pass `items=` and `param_grid=` by keyword. `OddsApi`
  users pass the kick-off dates and moments in the grid instead of a schedule and `moments=`.
- **Credits:** `OddsApi` cannot spend credits by accident. With no grid naming the seasons, `get_items()` and
  `get_data()` raise before any request.
