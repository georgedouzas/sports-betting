# Proposal

## Why

Bookmakers price booking points, where a yellow card counts 10 and a red card 25, and cards totals, where a red counts
two, but the library settles a market only on a count a source carries as it is, so neither can be settled from the
yellow and red cards football-data records (#204). The statistic-markets change left weighted counts out because
each bookmaker weighs them its own way, and that is a reason to let the caller give the weights, not to leave the
markets out.

## What Changes

- `DataLoader` takes `weighted_statistics`, a mapping from the name of a new statistic to the weights of the counts it
  adds, such as `{'booking_points': {'yellow_cards': 10, 'red_cards': 25}}`. The default `None` adds none.
- The dataloader adds the counts of each weighted statistic to every snapshot that carries all of its counts, running
  and of each period, `home_booking_points` and `home_booking_points_regulation` for both sides. The markets on it,
  such as `booking_points_total_over_regulation`, then settle as any statistic market does, and the counts become
  features as the counts they weigh do.
- `weigh_counts(counts, statistic, weights)` in `core` computes those columns from a frame of counts, so a source of
  one's own can carry a weighted statistic itself.
- A weighted statistic that is not snake case, is `score`, is a count a source already carries, or weighs a count no
  snapshot carries, raises `ValueError` naming it. A snapshot whose counts are missing has the weighted count missing.
- The MCP data tools and `build_dataloader` take `weighted_statistics` too, as the parity test requires.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `core/markets`: `weigh_counts` derives the counts of a weighted statistic.
- `dataloaders/data-extraction`: the dataloader adds weighted statistics and settles their markets.
- `interfaces/mcp-server`: the data tools and `build_dataloader` take `weighted_statistics`.

## Impact

- `src/sportsbet/core/_markets.py`, `src/sportsbet/core/__init__.py`, `src/sportsbet/dataloaders/_dataloader.py`,
  `src/sportsbet/mcp/_builders.py`, `src/sportsbet/mcp/_server.py` and the tests of each.
- `docs/overview/user_guide/dataloader.md`, a section on weighted counts.
- No new dependency.
