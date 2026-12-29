# Tasks

Each group ends green on `pdm run formatting`, `pdm run checks`, `pdm run docs build` and `pdm run tests`, read from
the nox session summary line.

## 1. The source writes the markets it prices

- [x] 1.1 Add a test in `tests/sources/common/test_football_data.py` of a season priced on the moneyline alone, and
  verify it fails first.
- [x] 1.2 Leave out of a season's odds the market columns no match prices, and the line columns of the markets left
  out, in `_build_snapshots`.

## 2. The dataloader targets the markets every season prices

- [x] 2.1 Add the two scenarios as tests in `tests/dataloaders/test_dataloader.py`, with empty market columns written
  by the test source, and verify they fail first.
- [x] 2.2 Build `targets_` from the markets `odds_type_` prices in every season, and pivot `O` from those markets.
  Update the `targets_` docstring.
- [x] 2.3 Run the full gate, and the England plus Argentina extraction against the live feed, and record the results.
