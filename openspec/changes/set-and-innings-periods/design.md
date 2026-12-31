# Design

## Context

The period vocabulary lives in `src/sportsbet/core/_markets.py`: `HALVES`, `QUARTERS`, `THIRDS`, `OVERTIME`,
`MARKET_PERIODS` and `PERIOD_PARTS`, the parts each derived period is summed from. `parse_market` reads the period from
the right and takes two tokens when they form a period, otherwise one. `_read_period_scores` reads a period or derives
it from its parts, and `_derive_game_scores` adds `overtime` to `regulation`, taking a missing overtime as zero. The
dataloader settles in play only the periods in `IN_PLAY_PERIODS` and reads a period that ends in play from
`PERIOD_ENDS`, which only soccer fills. The sources read the vocabulary from the core and name their columns with it.

## Goals / Non-Goals

**Goals:**

- Name and settle the periods tennis, baseball and hockey markets use, in the same grammar as every other period.
- Keep every existing name and every existing settlement unchanged.

**Non-Goals:**

- A market on a period that ends in play, such as the first hockey period at 20 minutes. `PERIOD_ENDS` gains no sport.
- Games, points, tie-breaks or innings halves as periods. A tennis game is a statistic, and half innings are not priced
  by the books the library reads.
- Any source. The tennis source (#140) and the ESPN sources (espn-stats-sources) consume this change.

## Decisions

### The periods are tuples beside the existing ones

`SETS = ('first_set', ..., 'fifth_set')` and `INNINGS = ('first_inning', ..., 'ninth_inning')`, with
`FIRST_FIVE_INNINGS = 'first_five_innings'` and `SHOOTOUT = 'shootout'`, join `MARKET_PERIODS`, and `sportsbet.core`
re-exports `SETS`, `INNINGS` and `SHOOTOUT` for the sources to name their columns with, as it does `QUARTERS`. Five
sets cover a best-of-five match, and nine innings the regulation of baseball. An alternative, a numbered period such as
`set_1`, reads unlike every period the library has and unlike the names bookmakers use.

### Parsing tries the longest period first

`parse_market` tries a period of three tokens, then two, then one, and takes the first that is a period. Only
`first_five_innings` has three, and no period is a suffix of a longer one in a way that changes a parse, since the
statistic is the rest and `five_innings` is no period. The alternative, joining the words with another separator, would
break the snake-case grammar every name follows.

### The derivations are entries in `PERIOD_PARTS`

`first_five_innings` maps to `INNINGS[:5]`, and `regulation` gains `INNINGS` beside the halves, the quarters and the
thirds. No set enters `PERIOD_PARTS`, since a match ends after a variable number of sets and the sum of the sets played
is the `game` score the tennis source already supplies. A set not played is missing, so `_read_period_scores` returns a
missing value for it and the market's settled value is missing with no new code path.

### The shootout joins the game derivation

`_derive_game_scores` adds `shootout` after `overtime`, each filled with zero where missing, so soccer and basketball
are unchanged. The source writes one for the shootout winner, the bookmakers' convention, rather than the shootout
goals, which no book settles a hockey game on. Extra innings reuse `overtime`, since they are what overtime is in
baseball and `game` already means regulation plus overtime.

## Risks / Trade-offs

- [A baseball home side that does not bat in the ninth has no ninth inning] → The ESPN baseball source records it as
  zero, which is what the side scored, so `regulation` derives. That rule lives in the source's spec.
- [A sixth set or a tenth inning is not named] → No book prices one. Extra innings settle only through `overtime`.
- [Moneyline `draw` exists on a set, though a set has no draw] → It settles lost, as a basketball `draw_game` does.
