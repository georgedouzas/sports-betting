# Design

## Context

See proposal.md, Why. Today the parts fit together like this:

- A statistics source computes the outcome columns itself, through `derive_market_outcomes`, from home and away points.
  An odds source names its price columns after the same markets.
- The dataloader is market-agnostic. It takes the odds' value columns as `targets_` and copies the statistics columns of
  the same names into `Y` at the target moment.
- Evaluation parses market names again, in `derive_complementary_events` (prefix rules and the fixed list
  `OUTCOME_MARKETS`). It assumes a binary outcome everywhere: the unit return is `outcome * odds - 1`, and a value bet is
  `p * odds > 1`.

Two constraints shape the approach:

- A line market can't be settled where it's settled today. Its line is in the odds, and the statistics source never sees
  the odds.
- The constitution layers the packages as `core`, then `sources`, `dataloaders` and `evaluation`, then `mcp`. All three
  domain packages need the market model, so it belongs in `core`.

## Goals / Non-Goals

**Goals:**
- Name and settle markets in one place, shared by sources, the dataloader and the bettors.
- Keep every two-outcome target and every binary bettor behaving exactly as it does now, values included.
- Keep a dataloader of your own and a custom market working without the market model knowing about them.

**Non-Goals:**
- A plug-in registry for new market kinds. A custom market is a column the model doesn't know, grouped through
  `COMPLEMENTARY_EVENTS`.
- Alternate lines, exchange prices, or settlement from play-by-play data.

## Decisions

### Names follow the bookmakers' vocabulary
A market is `{kind}_{side}_{period}`, with each token taken from what bookmakers and odds feeds use:
- **Kinds:** `moneyline`, `spread` and `total`, as Pinnacle, the US books and The Odds API (`h2h`, `spreads`, `totals`)
  call them. The Asian handicap is a spread.
- **Sides:** `home`, `draw`, `away`, `over` and `under`.
- **Periods:** the books' abbreviations `1h`, `2h`, `1q` to `4q` and `1p` to `3p`, plus `regulation`, `game` and `ot`.
  `game` includes overtime, as a US book's "game" line does. `regulation` excludes it, as a soccer book's 90-minute
  market and a hockey book's "60-minute line" do.

No token contains an underscore, so a name splits into exactly three parts. A name also never contains `__`, so the
column grammar `{market}__{status}__{time}` is unchanged.

Alternatives considered:
- Keeping `home_win` and its siblings, with a period suffix only where it differs. Rejected: whether `home_win` counts
  overtime would stay implicit, which is the convention problem itself.
- Free-form names with a registry. Rejected: parsing by prefix is what made the current code brittle.

### Statistics supply scores; the dataloader settles
A statistics source emits:
- the running `home_score` and `away_score` on its in-play and post-play rows;
- the elementary period scores it knows, as `home_score_<period>`, on its post-play rows.

The dataloader settles each target that `parse_market` accepts, using `settle_markets(scores, lines, markets)` from
`core`. The scores come from the statistics, and the lines from the selected provider's odds at the latest odds moment
the input horizon allows. A target the model doesn't know is copied from the statistics, as it is today.

Alternative considered: odds sources hand lines to statistics sources. Rejected: the two kinds of source are deliberately
independent, and the dataloader is the only place where both are present.

### A settled value is one number per bet
`Y` holds `(1 + won - lost) / 2` for each bet: 0 lost, 0.25 half lost, 0.5 void, 0.75 half won and 1 won.
- The encoding can be inverted: the won share is `max(2y - 1, 0)` and the lost share is `max(1 - 2y, 0)`.
- A market that cannot void keeps the values 0 and 1, so existing targets, recorded backtests and binary classifiers are
  unchanged.
- The unit return `won * (odds - 1) - lost` reduces to `y * odds - 1` for those markets.

Alternative considered: a separate settlement frame beside `Y`. Rejected: it would add a fourth extraction output and
change every signature, only to carry information one column already can.

### Value bets use the win probability and the void share
The expected unit return is `odds * P(win) + P(void) - 1`, where a half win counts as half a win and a half settlement
counts half as void. `predict_proba` keeps its shape and meaning: the win probability. `predict_void_share` is new and
returns zero for any market that cannot void, so the value rule reduces to `p * odds > 1` there.

How the bettors fill it:
- `ClassifierBettor` derives both numbers from the class probabilities of each market's settled values.
- `OddsComparisonBettor` returns a void share of zero, because odds alone carry no push probability.

Only moneyline groups are scaled to sum to one. Within a line group, the win probabilities of the two sides don't sum to
one when a push is possible.

### Periods derive upward, and overtime is explicit
A source supplies only the periods its feed records:
- football-data: `regulation` and `1h`;
- EuroLeague: `1q` to `4q` and `ot`;
- NBA: `1q` to `4q` and `ot`.

The market model derives `1h` and `2h` from quarters, `regulation` from halves, quarters or periods, and `game` as
`regulation` plus `ot`. Where a source supplies `regulation` and no `ot`, `ot` is taken as zero. A market whose period
can't be derived is refused by name.

### Vendor conventions are mapped at the source
- football-data's 1X2, over/under 2.5 and Asian handicap are all 90-minute markets, so they become `regulation` markets.
- The Odds API's `h2h` is a 3-way 90-minute market for soccer and includes overtime for basketball. So `h2h` maps by the
  event's `sport_key` prefix, and `h2h_3_way` maps to `regulation`.
- Lines come from each outcome's `point`. A spread line is the home outcome's point.

### Odds formats convert at the source boundary
`BaseOddsSource.odds_format` is a class attribute, `decimal` by default. The base class converts prices, and leaves lines
alone, after `to_snapshots` and before schema validation. The schema then requires every price to be greater than one,
which catches a source that misdeclares its format.

## Risks / Trade-offs

- [Every market name changes, so saved dataloaders, saved bettors and user code break] → The commits are marked as
  breaking. The changelog gives the old-to-new table. A dataloader or bettor saved under the old names fails at load
  with an error naming the old market, rather than giving silently wrong results.
- [A line differs between providers and between moments] → `Y` settles against the selected `odds_type` at the latest
  moment the features may use. That is the line the bettor would bet, and it is stated in the spec.
- [The sources may not use the conventions assumed here] → Each is checked before mapping:
  - whether football-data's `AHh` is given from the home side (sample rows against known results);
  - whether The Odds API's quarter markets include overtime in `4q` (the vendor documentation);
  - whether ESPN's line scores per period are present (the free scoreboard endpoint).
- [Pushes make some classifiers see three to five classes where they saw two] → Only markets with whole or quarter
  lines can produce them. A classifier sees the classes `classes_` reports, and the tests cover a multi-class market.
- [More code paths in the dataloader] → Settlement is a pure function in `core`, tested on its own, and the dataloader
  only collects its inputs.

## Migration Plan

1. Add the market model to `core`, with its own tests. Nothing uses it yet.
2. Switch the sources to scores and lines, and the dataloader to settlement and line features, in one step, then
   regenerate the bundled and recorded samples.
3. Switch evaluation to the market model and the void share, and update the recorded backtest numbers. The two-outcome
   ones must not change.
4. Update the docs and the changelog's breaking table.

Rollback is reverting the change's commits. No persistent data outside the repository is migrated.

## Open Questions

- Whether The Odds API's period markets (`h2h_q1`, `totals_h1`) need the per-event odds endpoint for historical data.
  Either way the mapping is the same; only the cost quote changes.
