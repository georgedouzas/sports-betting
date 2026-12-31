# Proposal

## Why

A market is `{kind}_{side}_{period}` and settles on the score, so the library cannot name or settle a bet on any other
count a match keeps: corners and cards in soccer, rebounds and three-pointers in basketball, aces in tennis. Bookmakers
price these on every sport, OddsRelay (#142) serves them beside goals, and football-data and ESPN already carry counts
the library throws away (#188).

## What Changes

- A market name takes an optional statistic in front, `{statistic}_{kind}_{side}_{period}`, such as
  `corners_total_over_regulation`, `corners_moneyline_home_regulation` or `rebounds_spread_home_game`. A statistic is
  any snake-case name. A name without one settles on the score, as today, so every existing name keeps its meaning.
  `score` is not written as a prefix, so each market has one name.
- `parse_market` reads the name from the right, period, side and kind, and the rest is the statistic. `Market` gains
  the field `statistic`, `score` by default, and the properties `name` and `line`, the market's canonical name and the
  column of its line. **BREAKING**: `Market` has four fields, so code that unpacks it into three names breaks.
- A line column takes the same prefix, `corners_total_line_regulation`, and `is_line` accepts it.
- `settle_markets` settles a market on the counts of its statistic, `home_<statistic>_<period>` and
  `away_<statistic>_<period>`, with the score's columns `home_score_<period>` unchanged. Periods are derived the same
  way for every statistic, and pushes, quarter lines and voids are unchanged.
- `group_markets`, and with it margin removal and the bettors' complementary events, group by statistic as well as kind
  and period, so corners totals never share a group with goals totals.
- The dataloader settles a statistic market in play on the running count `home_<statistic>` and `away_<statistic>`,
  and a period ending in play on the in-play row there, as it does the score.
- A statistics source carries a statistic's counts as it carries the score: the running count on its in-play and
  post-play rows, and the count of each period it records on the row where the period ends.
- football-data carries `corners`, `shots`, `shots_on_target`, `fouls`, `yellow_cards` and `red_cards` for the
  regulation time on its post-play rows, in the seasons that record them.
- `NBAStatsSource` carries `rebounds`, `assists` and `three_pointers`, the three-pointers made, for the whole game on
  its post-play rows.

The EuroLeague feed records only the score, so that source does not change. No bundled odds source prices a statistic
market yet. A source of one's own can, and OddsRelay's would.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `core/markets`: the market grammar takes a statistic, lines carry it, settlement reads its counts, and groups keep
  statistics apart.
- `sources/source-contract`: a statistics source names a statistic's counts as it names the score, and an odds source
  names a statistic line with the market's prefix.
- `dataloaders/data-extraction`: a statistic market settles from its counts, in play and post play.
- `sources/football-data`: the post-play rows carry the counts of the feed.
- `sources/nba`: the post-play rows carry the team counts of the ESPN scoreboard.

## Impact

- `src/sportsbet/core/_markets.py`, `src/sportsbet/dataloaders/_dataloader.py`,
  `src/sportsbet/sources/_common/_football_data.py`, `src/sportsbet/sources/_common/_basketball.py`,
  `src/sportsbet/sources/_stats/_nba.py`, and the tests of each.
- `docs/overview/user_guide/dataloader.md` (the Markets section), `docs/overview/user_guide/sources.md` and
  `docs/examples/sources/plot_custom_source.py`.
- No new dependency.
