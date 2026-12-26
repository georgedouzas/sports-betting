# Design

## Context

The motivation is in proposal.md, under Why. Today:
- `BaseSource` declares only an abstract `get_data(items)`.
- `BaseStatsSource.get_items()` and `BaseOddsSource.get_items(schedule=None)` are separate abstract methods.
- `DataLoader._download`:
  1. lists the statistics items and, unless `needs_schedule`, the odds items;
  2. intersects their seasons and filters them by `param_grid` (`_select_seasons`, `_select_items`);
  3. downloads the statistics;
  4. builds a schedule frame from them for `OddsApi`.
- `OddsApi.get_items(schedule)` reads `league`, `division`, `year`, `date`, and the moments when `moments=None`. It
  ignores the teams.

## Goals / Non-Goals

**Goals:**
- One selection rule, in `BaseSource`, used by every source and by the dataloader.
- `OddsApi` described entirely by the grid. A grid that doesn't name the seasons spends no credits.
- The dataloader keeps choosing the seasons before it downloads anything.

**Non-Goals:**
- No change to the snapshot frames a source returns, or to the market model.
- No change to how `DataLoader.param_grid` selects seasons. It stays restricted to `league`, `division` and `year`.
- No validation of grid keys against the `params` a source's items carry.

## Decisions

### Template methods in `BaseSource`

`get_items(*, param_grid=None)` validates the grid, calls `self._get_items(param_grid)` and keeps the items that
match. `get_data(*, items=None)` calls `self._get_data(self.get_items() if items is None else items)`.

This is the pattern the bettors already follow (`fit` → `_fit`, `predict_proba` → `_predict_proba`). Each source only
says what it holds and how to read it.

- **Alternative: keep the public methods abstract.** Every source would then repeat the default and the filter.
- **Alternative: a filter function the caller applies.** That keeps today's split, which is the asymmetry this change
  removes.

### `_get_items` receives the grid

`_get_items(param_grid)` receives the validated grid, which may be `None`.
- **Sources with a catalogue** (football-data, sample, NBA, EuroLeague) ignore it and return everything.
- **`OddsApi`** builds its items from it.

The base then filters the result again. For `OddsApi` this changes nothing, since the items it builds already match.
Filtering in one place keeps the contract: `get_items` always returns the items matching the grid.

- **Alternative: `_get_items()` without arguments plus a separate hook for building items.** That would bring back a
  second path for one vendor.

### Grid matching

A grid matches the way `DataLoader.param_grid` does (`ParameterGrid` semantics):
- a dict of lists, or a list of dicts matched as their union;
- an item matches a dict when each key its `params` carry holds a listed value;
- a key the item's `params` lack doesn't constrain it.

That last rule lets the dataloader pass one kind of grid to any odds source. `FootballDataOdds` items carry no `date`
or moment, so those keys select nothing away from them.

The shared helpers are module-level functions in `_base.py`: `_check_param_grid(param_grid)` returns a list of dicts
or raises `TypeError`, and `_match_params(params, grid)`. Both are private, and they aren't re-exported.

### `OddsApi` reads seasons, dates and moments from each dict

For each dict of the grid:
1. **Season.** `league`, `division` and `year` are required, or `ValueError` names the missing keys. Every
   combination of their values that maps to a vendor sport is a season.
2. **Moments.** The moments are the combinations of `event_status` × `event_time`, defaulting to `[('preplay', 0)]`.
   A combination at `postplay`, or `preplay` at a minute other than 0, raises `ValueError` naming it.
3. **Items.** For each `date` in the dict, there is one historical item per distinct snapshot instant and moment. Its
   params are `{league, division, year, date, event_status, event_time}`, and items with equal params are
   de-duplicated. Each season also gets one live item, with the season params only.

The old `MOMENTS` constant (`preplay` 0 and `inplay` 45) is deleted, along with `moments=`, `_list_moments` and
`needs_schedule`.

- **Alternative: default to every moment the vendor can price.** In-play minutes have no upper bound, so that set is
  infinite.
- **Alternative: skip invalid combinations silently.** A product like `['preplay', 'inplay']` × `[0, 45]` would then
  quietly drop `preplay` at 45. Raising tells the user to write a list of dicts instead.

### How the dataloader selects

`_download` becomes:
1. `catalogue = stats.get_items()`. The seasons are the catalogue's seasons filtered by `param_grid`, or each league's
   latest season for fixtures, as today.
2. `stats.get_data(items=...)`, with the catalogue items of those seasons. `_select_items` filters the catalogue it
   already holds, because calling `get_items(param_grid=...)` again would read the feed's index pages a second time.
3. With an odds source, it builds one grid per season and non-`postplay` statistics moment. Each grid adds the season's
   kick-off `date` values (the upcoming ones for fixtures) and the moment's `event_status` and `event_time` in minutes.
   A season without matches gets a grid of its season alone. The odds items come from one
   `odds.get_items(param_grid=odds_grid)` call.
4. It keeps only the statistics of the seasons the odds items name. This is the intersection "The candidates SHALL be
   the combinations both sources publish". `OddsApi` names every mapped season through its live items.
5. `odds.get_data(items=odds_items)`.

- **Alternative: intersect before downloading the statistics, with a first `odds.get_items(param_grid=season_grid)`.**
  A source with a catalogue would read its index pages twice. The paired free sources hold the same seasons, so
  downloading statistics for a season with no odds is rare.

### MCP

`odds_moments`, `_parse_moments` and their build error are removed. The moments reach `OddsApi` through the
dataloader, from the statistics, which is what the default already did.

## Risks / Trade-offs

- **[A misspelled grid key constrains nothing, so `{'leage': ['England']}` selects everything]** → Document it in
  `get_items`. For `OddsApi`, a missing `league` raises, so the paid source is safe.
- **[`get_data()` downloads every item of a catalogue source, hundreds of football-data files]** → The docstring says
  so. The default is something a caller asks for, never something the dataloader does.
- **[Custom sources break on the method renames]** → This is part of the major release. The migration notes in the
  source-contract delta and the custom-source example show the rename.
- **[Grids for `OddsApi` get long, one dict per season and moment]** → The dataloader builds them. A user calling
  `OddsApi` directly writes one dict per moment, which the `plot_odds_api.py` example shows.
- **[The `date` values are compared by equality with the kick-off instants]** → The dataloader passes the statistics'
  UTC timestamps unchanged, and `OddsApi` puts the same values in its item params.
