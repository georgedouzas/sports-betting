# Design

## Context

`_map_odds_names` pairs the rosters of one league and season by spelling: identical names first, then the best
abbreviation above a score and a margin. A name that scores too low is left over, and its matches are dropped.

## Goals / Non-Goals

**Goals:**

- Pair a club whose names do not look alike, and a club spelled two ways in a season, with no alias.
- Keep every pairing that holds today, and never pair a name whose fixtures disagree.

**Non-Goals:**

- Two left-over names that only ever meet each other. Neither has a paired opponent, so an alias still covers them.
- Removing the second row of a match listed under two spellings. The dataloader pivots with `aggfunc='first'`.

## Decisions

### Fixtures are the evidence

For each left-over name, the pass reads its odds rows whose opponent is paired. Each row points at the statistics
clubs that meet that opponent on the same side within 36 hours, the tolerance the join already uses. The name pairs
when all its rows point at one club. A club that another name already pairs with needs one such row, and any other
club needs two, `MIN_FIXTURES`. The pass repeats until it pairs nothing new.

Two rows agreeing means two matches of the odds name fall on the days, sides and opponents of one club's matches, and
of no other club's. A wrong pair would need another club to share both. OddsRelay checked the 36 names this rule adds
on its data against a table of known names, and all of them agreed.

Alternative considered: a second spelling of a placed club only. It kept the rule that the resolver pairs nothing
unlike without confirmation, but it left 112 of 1,238 OddsRelay matches and 642 of 5,489 FootballOddsAPI matches
unpaired, most of them clubs with one unlike spelling.

### `Dundee` and `Dundee United`

A name whose rows point at both stays unpaired, as does a name with one row for a club nobody has placed.

## Risks / Trade-offs

- A pair the fixtures get wrong is silent, like any pairing. Two agreeing fixtures make that unlikely, and `aliases`
  still override the pairing.
- The pass scans the rows of the left-over names once per new pair, which is small beside the join.
