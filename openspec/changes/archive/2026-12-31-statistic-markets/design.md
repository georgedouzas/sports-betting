# Design

## Context

`core/_markets.py` holds the market model. `parse_market` splits a name into three tokens, kind, side and the rest as
the period, and `settle_markets` reads `home_score_<period>` and `away_score_<period>`, deriving a period from its
parts where a source does not carry it. The dataloader passes `settle_markets` only the columns starting with
`home_score_` and `away_score_`. In play it builds the `regulation` and `game` scores from the running `home_score`
and `away_score`, and `_read_ended_periods` reads the in-play `home_score` where a period ends. `group_markets` keys
its groups by kind and period, and margin removal and the bettors' complementary events build on it.

football-data already reads corners, shots, shots on target, fouls and cards into its modelling frame as `home_<stat>`
and `away_<stat>`, and uses them only for form features. ESPN's scoreboard gives each competitor of a finished game a
`statistics` list with `rebounds`, `assists` and `threePointFieldGoalsMade` among others. The EuroLeague games feed
carries only the score and its partials.

## Goals / Non-Goals

**Goals:**

- One market model for any count of any sport: the score stays the default, and any other count is named in front.
- Every existing market name, line column and score column keeps its meaning.
- The bundled statistics sources carry the counts their feeds already give.

**Non-Goals:**

- A fixed list of statistics in `core`. A list would stop a source of one's own from naming a count the library has
  not met. The bundled sources' names are documented instead, for other sources to reuse.
- Odds for statistic markets in a bundled odds source. football-data's and The Odds API's endpoints that the sources
  read carry none. A source of one's own, or OddsRelay's, prices them.
- Weighted counts such as booking points or a cards count where a red counts twice. Each bookmaker weighs them its own
  way, so they are left to the source that knows the convention.

## Decisions

### The statistic goes in front, and the name is read from the right

`corners_total_over_regulation` reads as it is spoken, and it sorts beside the other corners markets. The period, the
side and the kind come from closed vocabularies, so `parse_market` reads them from the right. The period is the last
token, or the last two where they form a period such as `first_half`, then the side, then the kind. Whatever is left
is the statistic, so a statistic of several words, `shots_on_target`, needs no separator. No period ends with a token
that is itself a period, so the read is never ambiguous.

Alternative considered: the statistic last, `total_over_regulation_corners`. Reading it needs the same right-hand
search for the period, but the name reads backwards, and a period followed by more words is harder to scan.

### `score` is the default and is never written

A market without a prefix is a market on the score, so every name that exists keeps its meaning. Writing
`score_total_over_regulation` would give one market two names, which the Duplication rule forbids, so `parse_market`
refuses it and says to drop the prefix. A statistic must be snake case, lowercase letters, digits and single
underscores, because `__` separates the parts of a column name.

### `Market` gains `statistic` last, with the properties `name` and `line`

`Market(kind, side, period, statistic='score')` keeps the positional fields in their order, so
`Market('moneyline', 'draw', 'regulation')` still builds a score market. `name` gives back the canonical name, without
the prefix for the score. `line` gives the line column of a `total` or `spread` market, and `None` for a moneyline.
`group_markets` and `settle_markets` use them, so the naming of a market and of its line lives in one place.

### Settlement reads `home_<statistic>_<period>` and keeps every rule

`_read_period_scores` takes the statistic and reads `home_<statistic>_<period>`. The score's columns are already
`home_score_<period>`, so the score is simply the statistic `score`. Deriving a half from quarters, `regulation` from
halves and `game` from `regulation` plus `overtime` works for any count. Moneyline, total and spread settlement,
pushes and quarter lines are unchanged.

### The dataloader passes the counts of every statistic its markets need

Post play, the dataloader passes the moment's `home_*` and `away_*` columns, so settlement finds any statistic.
`_read_ended_periods` reads, for each statistic its markets settle on, the in-play `home_<statistic>` where a period
ends. In play, the running count of each statistic becomes its `regulation` and `game` counts. A market whose
statistic the statistics never count raises the same `ValueError` the score does for a period nobody carries, naming
the statistic.

### Source names: football-data's and the NBA's

football-data's modelling columns become `corners`, `shots`, `shots_on_target`, `fouls`, from `fouls_committed`,
`yellow_cards` and `red_cards`, all for `regulation`, since its matches have no extra time. The NBA's become
`rebounds`, `assists` and `three_pointers`, for `game`. ESPN's statistics are the whole game, overtime included,
with no split by period.

## Risks / Trade-offs

- [`Market` has a fourth field, so `kind, side, period = parse_market(name)` breaks] → It is a breaking change of the
  public tuple. The changelog says so. Building a `Market` from three values keeps working.
- [A name that was not a market can become one, such as `xg_total_over_regulation`] → Only a column with a
  market's shape changes meaning. A source carrying such a column as a statistic would now see it treated as a market,
  which is the intent.
- [football-data counts are missing in older seasons and some leagues] → A season without a statistic carries no
  column for it, as the adjusted features already do. A dataloader predicts only the markets every selected season
  prices, so a missing count shows up as a missing target only where odds price it.
