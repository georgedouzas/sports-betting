## 1. Builder

- [x] 1.1 Raise `BuildError` in `_build_odds_source` when `markets` or `regions` is given for a source outside
  `KEYED_SOURCES`, naming the source and the arguments.
- [x] 1.2 Test `build_dataloader(stats='football_data', odds='football_data', ...)` with `odds_markets`, with
  `odds_regions` and with both.

## 2. Gate

- [x] 2.1 Run formatting, checks, the docs build and the tests on 3.12, 3.13 and 3.14.
