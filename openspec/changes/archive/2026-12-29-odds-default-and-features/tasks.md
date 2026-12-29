# Tasks

Each group ends green on `pdm run formatting`, `pdm run checks`, `pdm run docs build` and `pdm run tests`, read from
the nox session summary line.

## 1. Regression tests first

- [x] 1.1 Add a dataloader test that extracts the England sample with only `stats` and `odds`, and checks that `X`,
  `Y` and `O` have one row per match and `odds_type_` is `market_average`. Verify it fails before the fix.

## 2. The default odds type

- [x] 2.1 Declare `default_odds_type: ClassVar[str]` on `BaseOddsSource` with a `TypeError` for a concrete subclass
  without it, tested in `tests/sources/test_base.py`.
- [x] 2.2 Declare `market_average` on `FootballDataOddsSource` and `SampleSoccerOddsSource`, and `pinnacle` on
  `OddsApiOddsSource`, with a test each. Add it to the test doubles and the documented example sources.
- [x] 2.3 Resolve `odds_type_` in the dataloader, keep every provider in `odds_`, and raise `Invalid odds type` naming
  a default the odds lack, tested in `tests/dataloaders/test_dataloader.py`.

## 3. Odds features

- [x] 3.1 Add `compute_implied_probabilities` to `core`, exported, with the two scenarios of the markets delta as
  tests and a doctest.
- [x] 3.2 Build every provider's probability and line features in `_build_inputs` for training and fixtures, and take
  the bet moment, the settlement lines and `O` from `odds_type_`, with tests for the features scenarios.

## 4. Football-data missing prices

- [x] 4.0 Treat a football-data price of 1 or less as missing, with a regression test in
  `tests/sources/common/test_football_data.py` that fails before the fix. Found by the docs build once every provider
  was validated.

## 5. Documentation

- [x] 5.1 Update the dataloader and sources guides, the examples and the MCP `odds_type` description, and run the
  strict docs build.
- [x] 5.2 Run the full gate and record the result.

Result of 5.2, run on 2026-12-29: formatting, checks, the strict documentation build and 432 tests on Python 3.12,
3.13 and 3.14 at 98.02% coverage, all green.
