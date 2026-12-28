# Design

## Context

The period codes are defined once in `core/_markets.py` (`MARKET_PERIODS`, `PERIOD_PARTS` and the `2h` special case)
and spelled again by each source when it names its score columns: `_football_data.py` (`PERIOD_SCORES`),
`_basketball.py` (`PERIODS`), `_nba.py` and `_euroleague.py` (`_score_{quarter}q`, `_score_ot`), and `_odds_api.py`
(`PERIOD_SUFFIXES`). The form feature names are built in `_football_data.py` (`_extract_features`) and `_basketball.py`
(`FEATURES`). The sample source reads two bundled CSV files per season, which carry the old column names.

At a post-play target, `DataLoader._settle_markets` reads every `home_score_<period>` column of the post-play row and
hands them to `settle_markets`. It never looks at an in-play row.

This change rewrites the "Football-data form features" requirement that `fix-football-data-form` also rewrites. The
delta here already carries that change's wording and scenarios under the new names.

## Goals / Non-Goals

**Goals:**

- One spelling of each period, written in one place and read by every source.
- One name for one feature across sports.
- A period score stored once, on the row of the moment the period ends.

**Non-Goals:**

- Aliases or deprecation warnings for the old names. The project renames without aliases, as `rename-sources` did.
- New periods, new markets or new features.
- Extra-time or penalty handling for cup matches. No source reads a cup feed today.

## Decisions

### Period names are constants the sources import

`core` exposes the period names, and the sources build their column names from them instead of spelling `'1q'` again.
A rename then touches one tuple. Alternative: a find-and-replace in every module, which leaves the duplication that
let the names drift.

### Spelled-out periods

`first_half`, `second_half`, `first_quarter` to `fourth_quarter`, `first_period` to `third_period` and `overtime`. The
user chose these over `half_1`-style names because they read as English. `regulation` and `game` stay, since they are
words already.

### The parser reads the period as the rest of the name

`parse_market` split a name on every underscore and required three parts, which a spelled-out period such as
`first_half` breaks. It now splits off the kind and the side and reads the rest as the period, so
`moneyline_home_first_half` parses to the period `first_half`. Kinds and sides carry no underscore, so the split is
unambiguous. Alternative: join the period words without an underscore (`firsthalf`), which reads worse.

### Sport-neutral feature names

`score_for` and `score_against` name what a team scored and conceded in any sport, so a model that reads both sports
sees one feature. Soccer's league points become `league_points`, which cannot be confused with basketball points.
Basketball keeps `wins`, since a draw cannot happen there and `league_points` would mean nothing.

### Settling a period from the row where it ends

`_settle_markets` gains a lookup for the periods the post-play row lacks: for the source's sport, a mapping from period
to the in-play `event_time` at its end, `{'soccer': {'first_half': 45}}`. For each such period whose in-play row exists,
the dataloader reads that row's `home_score` and `away_score` as `home_score_first_half` and `away_score_first_half`,
then calls `settle_markets` as before. `second_half` keeps deriving from `regulation` less `first_half`.

The mapping is keyed by sport because 45 minutes is the end of the first half only in soccer. A basketball source has
no in-play row today, and when one is added its quarter ends differ by league (12 minutes in the NBA, 10 in the
EuroLeague), so it would add its own entry.

Alternatives considered: drop the 45-minute in-play row and keep the post-play column, which loses football-data's only
in-play moment; or keep both and document the duplication, which leaves the fact in two places.

### The post-play score is the whole match

The contract states it. No code changes for it: the basketball sources already put the total including overtime there,
and football-data and the sample source read league matches, where full time ends the match. A test pins each case.

## Risks / Trade-offs

- [Every caller with a period market or a form feature in its code breaks] → The proposal marks it **BREAKING**. The
  user guide and the examples show the new names, and the release notes list the mapping from old to new.
- [Bundled sample files edited by hand drift from what the sources produce] → A test reads the sample statistics and
  checks their columns against the names the football-data source produces.
- [A first-half market at a post-play target needs the in-play row, which a caller may have filtered out] → The
  dataloader reads the source frame before any moment filter, so the row is there whenever the feed had a half-time
  score. Without it the market stays unsettled, as it does today when `home_score_1h` is missing.
- [Two open changes rewrite the same requirement] → `fix-football-data-form` is archived first. This change's delta
  already includes its wording, so archiving this one second keeps both.

## Migration Plan

1. Archive `fix-football-data-form` before this change.
2. Rename in one commit, since a half-renamed tree fails the market parser.
3. Release under a breaking version, with the old-to-new name table in the changelog.
