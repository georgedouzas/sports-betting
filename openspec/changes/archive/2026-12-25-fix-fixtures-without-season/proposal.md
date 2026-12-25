# Proposal

## Why

`get_data` raised `IndexError` for fixtures items given without their season files, as in
`stats.get_data(all_items[-30:-10])`, which selects only fixtures items. The fixtures were added only to a season read
from its file, so with no season file there was nothing to add them to.

## What Changes

- A fixtures item whose season file is not among the items gets a season with no played matches, so its upcoming
  matches still get a `preplay` statistics row, with no form, and `preplay` odds rows.
- Only the seasons the fixtures items name get such a season, so the other leagues the fixtures file lists stay out.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/football-data`: "Football-data upcoming matches" covers fixtures items without their season files.

## Impact

- Code: `src/sportsbet/sources/_common/_football_data.py`.
- Tests: a regression test in `tests/sources/common/test_football_data.py`.
