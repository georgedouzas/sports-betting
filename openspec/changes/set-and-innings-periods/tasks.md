# Tasks

## 1. Period vocabulary

- [ ] 1.1 Add `SETS`, `INNINGS`, `FIRST_FIVE_INNINGS` and `SHOOTOUT` to `src/sportsbet/core/_markets.py`, add them to
  `MARKET_PERIODS`, re-export `SETS`, `INNINGS` and `SHOOTOUT` from `sportsbet.core`, and verify `MARKET_PERIODS` keeps
  every existing period in its order with the new ones after it.
- [ ] 1.2 Make `parse_market` try a period of three, two, then one tokens, and verify with tests that
  `spread_home_first_five_innings` and `games_total_over_second_set` parse as the spec's scenarios say and every
  existing parsing test passes.

## 2. Settlement

- [ ] 2.1 Add `first_five_innings` and the nine-inning `regulation` to `PERIOD_PARTS`, and verify the "first five
  innings" scenario with a test in `tests/core/test_markets.py`.
- [ ] 2.2 Add `shootout` to the game derivation in `_derive_game_scores`, zero where missing, and verify the shootout
  and extra-innings scenarios with tests, and that the existing overtime tests pass unchanged.
- [ ] 2.3 Verify with tests that a set market on a missing set has no settled value and that a games total on a set
  settles on `home_games_first_set` and `away_games_first_set`.

## 3. Documentation

- [ ] 3.1 Add the sets, the innings, `first_five_innings` and `shootout` to the table of periods in
  `docs/overview/user_guide/dataloader.md`, and say that tennis scores sets and counts games as a statistic, then
  verify `pdm run docs build` passes in strict mode.

## 4. Gate

- [ ] 4.1 Run `pdm run formatting`, `pdm run checks`, `pdm run docs build` and `pdm run tests`, and verify each nox
  session summary reports success.
