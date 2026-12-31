## 1. Builder

- [x] 1.1 Raise `BuildError` in `_build_odds_source` when `bookmakers` is given and the source is not
  `OddsRelayOddsSource`, naming the source.
- [x] 1.2 Test `build_dataloader(stats='football_data', odds='odds_api', odds_bookmakers=['unibet'])` raises it.

## 2. Gate

- [x] 2.1 Run formatting, checks, the docs build and the tests on 3.12, 3.13 and 3.14.
