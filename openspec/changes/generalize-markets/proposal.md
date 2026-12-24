# Proposal

## Why

The library knows five soccer markets by name, `home_win`, `draw`, `away_win`, `over_2.5` and `under_2.5`, and parses
them by string prefix in three unrelated places. That works for soccer full-time markets and nothing else:

- A basketball totals line differs from game to game, so `over_<line>` names a different market in every game. The
  Odds API source reads only the point 2.5, so it drops every basketball total.
- Handicaps and spreads, which carry a line, can't be expressed at all. football-data publishes Asian handicap prices and
  lines, and the source drops them.
- A bet is either won or lost. A push on a whole line refunds the stake, and a quarter line splits it into two halves,
  so neither can be scored.
- Whether `home_win` counts overtime is up to whichever source produced it. Soccer settles on 90 minutes, NBA moneylines
  include overtime, and nothing records which convention applies.
- Period markets (first half, quarters) can't be named. The scores they need are already in the feeds (football-data
  half-time goals, EuroLeague quarter partials).
- Every price is taken to be decimal. A source in American or fractional odds would silently produce wrong values.

## What Changes

- **BREAKING** A market is named `{kind}_{side}_{period}`, with each token drawn from a fixed vocabulary:
  - kinds: `moneyline`, `total` and `spread`
  - sides: `home`, `draw`, `away`, `over` and `under`
  - periods: `regulation`, `game`, `1h`, `2h`, `1q` to `4q`, `1p` to `3p` and `ot`

  `home_win` becomes `moneyline_home_regulation` for soccer and `moneyline_home_game` for basketball. `over_2.5`
  becomes `total_over_regulation`, whose line, 2.5, is now a value rather than part of the name. Every `Y` and `O`
  column, the sample data and the recorded test data follow.
- A market model in `sportsbet.core` parses names, says which period a market settles on, and settles a market:
  - `regulation` excludes overtime and extra time, and `game` includes them.
  - Line markets (`total`, `spread`) settle against a per-match line.
  - A whole line can be void, and a quarter line can be half won or half lost.
- **BREAKING** Statistics sources stop computing outcome columns. Each statistics source supplies scores instead:
  - a post-play row carries the score of each period the feed records, as `home_score_<period>` and
    `away_score_<period>`;
  - every in-play and post-play row carries the running score, as `home_score` and `away_score`.

  The dataloader settles each market the model knows from those scores and from the line the odds quote. A market column
  the model doesn't know is still taken from the statistics as it is, so a custom market and a dataloader of your own
  keep working.
- Odds sources quote the line of each line market beside its prices, as `total_line_<period>` and
  `spread_line_<period>`. The handicap is given from the home team's side. The dataloader adds those lines to `X` as
  features, since they are known when the bet is placed.
- **BREAKING** A `Y` value is the settled share of a bet: 0 lost, 0.25 half lost, 0.5 void, 0.75 half won, 1 won. A
  bet that cannot void keeps the values 0 and 1, so every existing two-outcome target keeps its meaning. A bet's unit
  return becomes its won share times its odds minus one, minus its lost share.
- **BREAKING** Bettors predict a void share beside the win probability. A market is a value bet where its odds times its
  win probability, plus its void share, exceeds one. When nothing can void this is the current rule. The complementary
  groups come from the market model: the sides of one kind and one period form a group. Only moneyline groups are scaled
  to sum to one.
- An odds source declares its `odds_format`: `decimal`, `american` or `fractional`. Prices are converted to decimal once,
  at the source boundary, and validated to be greater than one.
- The sources map the vendor conventions explicitly:
  - **football-data:** 1X2, over/under 2.5 and Asian handicap, all `regulation`, with the first and second halves from
    the half-time goals.
  - **The Odds API:** `h2h`, `totals` and `spreads`, mapped by the sport of each event. Soccer settles on `regulation`;
    basketball settles on `game`, except `h2h_3_way`, which is `regulation`. The period keys such as `h2h_q1` and
    `totals_1h` are accepted too.
  - **EuroLeague:** the four quarters and the extra periods.
  - **NBA:** the ESPN line scores per period.
- **BREAKING** `derive_market_outcomes` leaves `sportsbet.sources`, and `derive_complementary_events` leaves
  `sportsbet.evaluation`. Their work moves to the market model.
- In-play targets keep their convention. A market taken at an in-play target moment settles on the running score at
  that moment. Only `regulation` and `game` markets can be taken in play.

## Non-goals

- Markets of other kinds, such as both teams to score, double chance, player props or outrights. The column grammar and
  `COMPLEMENTARY_EVENTS` remain the way to add one, as a market column the model doesn't know.
- Alternate lines. A source quotes the main line of each market and each moment.
- Exchange prices, commission and lay bets.

## Capabilities

### New Capabilities

- `core/markets`: market names, periods and overtime, settlement of moneyline and line markets, settled values and unit
  returns, complementary groups and odds formats.

### Modified Capabilities

- `sources/source-contract`: statistics carry period and running scores instead of outcomes, odds carry lines, and an
  odds source declares its format. Market outcomes and their validation are removed.
- `sources/football-data`: market names, Asian handicap, the line of the totals, and the period scores.
- `sources/odds-api`: the vendor markets map to the market model by sport, with the lines.
- `sources/euroleague`, `sources/nba`: the period scores and the basketball market names.
- `sources/sample`: market names and scores.
- `dataloaders/data-extraction`: the targets are settled from the scores and the lines, and the lines become features.
- `evaluation/bettors`: groups from the market model, the void share, the generalized value rule and market names.
- `evaluation/backtesting`: the unit return of a settled share, and market names.
- `interfaces/mcp-server`: market names in its scenarios.

## Impact

- Code:
  - `core`: a new markets module.
  - `sources/_utils.py` is removed.
  - The football-data, basketball, Odds API, EuroLeague, NBA and sample sources change.
  - In the dataloaders, `_base.py` gains settlement and line features.
  - In evaluation, `_base.py`, `_classifier.py`, `_rules.py` and `_model_selection.py` change.
- Data: the bundled sample files in `src/sportsbet/sources/data/` and the recorded samples in `tests/sources/samples/`
  are regenerated under the new names.
- Users: saved dataloaders and bettors, and code naming markets, must use the new names. Grid-search results on line
  markets change, because pushes no longer count as losses.
- Docs: the user guide's market lists, the examples, and the agent guide's examples.
- Cost: verifying the Odds API period keys reads only the free sports list and the free live event list.
