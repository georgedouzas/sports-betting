# Proposal

## Why

The extra-league files of football-data carry goals but no shots, corners or cards, so the twelve `_adj_` form
features of their seasons are missing on every row, inputs no model can use (#178).

## What Changes

- A football-data season with no adjusted score in any match carries no `_adj_` feature. A selection that mixes it
  with a season that has them keeps the columns, missing on its rows.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/football-data`: the adjusted form features exist only for seasons that carry the numbers they need.

## Impact

- `src/sportsbet/sources/_common/_football_data.py` and `tests/sources/common/test_football_data.py`.
- A dataloader over such seasons alone has twelve fewer feature columns. Fixtures still take the training columns.
