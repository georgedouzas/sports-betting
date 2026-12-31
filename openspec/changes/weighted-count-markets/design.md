# Design

## Context

A statistic market settles on `home_<statistic>_<period>` and `away_<statistic>_<period>`, read from the snapshots or
derived from the parts of the period, and in play on the running `home_<statistic>` and `away_<statistic>`.
football-data carries `yellow_cards` and `red_cards` that way on its post-play rows, and its feed recorded booking
points, `HBP` and `ABP`, only in its earliest seasons. The statistic-markets change set weighted counts aside as a
non-goal, since each bookmaker weighs them its own way.

## Goals / Non-Goals

**Goals:**

- Booking points, cards totals and any other weighted sum of counts, settled and used as features, for every sport.
- The weights are the caller's, so the library holds no bookmaker's convention.

**Non-Goals:**

- A cap per player, such as the 35 points some bookmakers allow a player who is sent off after two yellows. The
  counts are per team, so a cap per player cannot be computed from them. A source that records booking points as the
  bookmaker counts them carries them as a statistic of its own instead.
- Reading football-data's `HBP` and `ABP`. Only a few early seasons record them, so a statistic carried in some
  seasons and weighted in others would mix two definitions.

## Decisions

### The caller gives the weights, and the dataloader applies them

Each bookmaker weighs cards its own way, 10 and 25 for booking points at one, 1 and 2 for cards at another, so no
weights in `core` would be right for every caller. A `DataLoader` parameter keeps the choice explicit and stored
unmodified, as the Contract rule wants, and it travels with the dataloader through `save_dataloader`. Applying it to
the snapshots after validation means the weighted counts go wherever the counts they weigh go: the settled targets, the
in-play running counts, the ended periods and the features.

Alternative considered: a derived statistic inside each source. Every source would need its own weights parameter for
the same arithmetic, and a pair of sources from different vendors would carry two definitions.

Alternative considered: weights named in the market, such as `cards_10_25_total_over_regulation`. The name would carry
numbers that are not part of how a bettor speaks of the market, and a line column would repeat them.

### `weigh_counts` is a core function

The sum of weighted counts is a fact about counts, not about the dataloader, and a source of one's own may want to
carry a weighted statistic itself. A public function in `core/_markets.py`, next to the settlement it feeds, serves
both. It weighs the running count and every period whose columns every weighted count carries, and leaves the derived
periods to the settlement, which already derives a half or a game from its parts.

### Conflicts fail loudly

A weighted statistic named for a count a source already carries would hide one of the two, so the extraction refuses
it. A weight on a count no snapshot carries is a typo or the wrong source, so it is refused rather than left as an
empty column. A count missing on one row, as when a feed did not record a match, leaves that row's weighted count
missing, as any missing count does.

### The MCP tools take the mapping as it is

`weighted_statistics` is a mapping of names to numbers, which a tool's JSON input carries directly, so the tools and
`build_dataloader` pass it through with no text form of their own, and the parity test holds.

## Risks / Trade-offs

- [A second yellow card] → A feed may count a player's second yellow and the red it brings as one card or two. The
  documentation says the weights apply to the team counts as the source records them.
- [A feature the caller did not ask for] → The weighted counts become features, the way the counts they weigh are.
  A model that should not see them drops them in its pipeline, as with any feature.
