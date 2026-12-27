# Design

## Context

`BaseSource.get_items` checks a grid with `check_param_grid(param_grid, GRID_KEYS)`, asks `_get_items` for the items
and keeps those `_is_selected` matches. A key an item lacks does not constrain it. `OddsApi._get_items` raises without
a grid, checks each dictionary names the seasons (`_check_seasons`), and falls back to the closing price when the
moments are left out (`_list_moments`). Without `date` it gives the live item alone. `DataLoader._build_odds_grid`
gives a season without matches a grid of its season alone, and a season with no priced moment a grid without moments.
The MCP `_read_available_params` reads the seasons out of the statistics' items itself.

## Goals / Non-Goals

**Goals:**

- One way to list what a source can select, the same for every source.
- One meaning for a key a grid leaves out, every value, with the keys a source cannot list made required.
- No request, and no credit spent, to list or to reject an incomplete `OddsApi` grid.

**Non-Goals:**

- Listing the kick-offs or the moments of `OddsApi`, which would cost requests to the events endpoint.
- Renaming the source classes, which `rename-sources` does.
- Checking that a listed `OddsApi` season has odds.

## Decisions

- **`get_all_params()` is a public method of `BaseSource`**, returning
  `list({tuple(params.items()): params for params in ...}.values())` of `get_items()`, so the order is the source's and
  each combination appears once. A football-data season's results and fixtures items share their `params`, so the
  duplicates are real.
- **`required_params: ClassVar[list[str]] = []`**, checked in `BaseSource.get_items` right after `check_param_grid`.
  No grid with a non-empty `required_params` raises the same `ValueError` as a dictionary missing every required key.
  The message names the source and the missing keys, e.g. "`OddsApi` requires every grid to name `date`,
  `event_status`, `event_time`." `ValueError` matches the other parameter checks.
- **`OddsApi.required_params` is all six grid keys.** Without the seasons, one kick-off would be asked of each of the
  38 mapped sports. `_check_seasons` and the `None` check in `_get_items` go, since the base checks them now.
  `_list_moments` reads the moments without a default and keeps its check of the priceable ones.
- **`OddsApi.get_all_params()` overrides the default**, since `get_items()` without a grid raises. It is
  `[{'league': league, 'division': division, 'year': year} for (league, division) in LEAGUES_MAPPING.values() for year
  in range(HISTORICAL_START.year, now.year + 2)]`, in the mapping's order. The year after the current one is listed
  because a season is named by the year it ends in, so a season under way may end next year.
- **The dataloader keeps one grid per season and moment.** A season without matches is skipped: no match needs odds.
  A season with no priced moment, statistics of results alone, gets the closing moment, `preplay` at 0, the moment
  every odds source prices, so `FootballDataOdds` keeps giving odds for it.
- **MCP `available_params` reads `stats_source.get_all_params()`.** Its spec is unchanged: it returns the combinations
  the statistics source publishes.

## Risks / Trade-offs

- **[Direct `OddsApi` callers break]** A grid without moments or dates now raises. → The change is marked breaking and
  the message names the missing keys. The `DataLoader` and the MCP server already name them.
- **[A listed season may be empty]** The vendor publishes no list of what it holds. → The docstring and the guide say
  the listing is what the source can ask for, and an empty season gives no rows.
