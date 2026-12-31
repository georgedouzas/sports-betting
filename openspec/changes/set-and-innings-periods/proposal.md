# Proposal

## Why

The market model names its periods for soccer, basketball and hockey: halves, quarters, three periods and overtime. A
tennis market settles on a set, a baseball market on an inning or the first five innings, and a hockey game can end in
a shootout, so none of them can be named or settled today. The tennis source (#140) and the hockey, American football
and baseball sources (#197, espn-stats-sources) need these periods before they can carry their scores (#196).

## What Changes

- The periods gain `first_set` to `fifth_set`, `first_inning` to `ninth_inning`, `first_five_innings` and `shootout`.
  Every existing period keeps its name and its meaning.
- `parse_market` reads a period of up to three words, so `total_over_first_five_innings` parses with the period
  `first_five_innings`.
- `first_five_innings` is derived from the first five innings, and `regulation` from the nine innings, as `first_half`
  is derived from two quarters today.
- `game` adds `shootout` to `regulation` and `overtime`, each taken as zero where a source does not supply it. A
  shootout counts one for the side that wins it, the way bookmakers settle a hockey game.
- In baseball `overtime` is the extra innings, so `game` is the nine innings and any extra innings.
- A set a match did not need, such as the fourth set of a match won in three, has no settled value, so its market is
  missing rather than lost.
- The user guide's table of periods lists the new periods and says which sport each serves.

Tennis keeps the score as the sets won, so `moneyline_home_game` is the match and `spread_home_game` the set handicap,
and the games are a statistic, as in `games_total_over_first_set`. A market on a period that ends in play, such as a
hockey first period at 20 minutes, stays out of scope, since no bundled source of these sports carries in-play rows.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `core/markets`: the periods gain sets, innings, the first five innings and the shootout, a period name can have three
  words, `game` counts the shootout, and a set not played has no settled value.

## Impact

- `src/sportsbet/core/_markets.py`: the period constants, `MARKET_PERIODS`, `PERIOD_PARTS`, `parse_market`,
  `_read_period_scores` and `_derive_game_scores`. `sportsbet.core` re-exports the new period tuples.
- `tests/core/test_markets.py`: tests for parsing and settling the new periods.
- `docs/overview/user_guide/dataloader.md`: the table of periods.
- No change to the dataloader, the sources or the MCP server, since they read the period vocabulary from the core.
