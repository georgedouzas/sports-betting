# Tasks

Each group ends green on formatting, checks, the strict docs build and the tests on every supported Python, read from
the nox session summary lines.

## 1. Market model in core

- [x] 1.1 Add `parse_market` and `is_market` to `sportsbet.core`, with the vocabulary of kinds, sides and periods. Test
  the "Market names" and "Parsing market names" scenarios in `tests/core/test_markets.py`.
- [x] 1.2 Add period derivation and `settle_markets` for moneyline, total and spread markets, with void and quarter
  lines. Test every settlement scenario of `core/markets`, including overtime and the period that can't be derived.
- [x] 1.3 Add `compute_unit_returns`, `group_markets` and `convert_odds`, and test their scenarios.
- [x] 1.4 Check that `core/_markets.py` imports no sibling package, and that its coverage is at least that of the rest
  of `core`.

## 2. Verify the vendor conventions before mapping them

- [x] 2.1 Check the sign of football-data's `AHh` against five sample matches with known results and prices. Record
  the result here.
  Result (2023-24 Premier League, `E0.csv`): `AHh` is the home team's handicap. Arsenal v Nott'm Forest -2 (home
  1.18), Brighton v Luton -1.5, Man United v Wolves -1.5, Newcastle v Aston Villa -0.75, and Burnley v Man City +1.5
  (home 9.02), each side priced near 1.9. So `spread_line_regulation` is `AHh` as it is.
- [x] 2.2 Read The Odds API's market documentation for `h2h`, `h2h_3_way` and the period keys in basketball and soccer,
  and record whether `4q` includes overtime. Adjust the mapping if it does.
  Result: the market page says `h2h` "includes the draw for soccer" and says nothing about overtime, for `h2h` or for
  any period. The bulk odds endpoint documents only `h2h`, `spreads` and `totals`; the period keys are served per event.
  Spreads quote a `point` per outcome, with opposite signs. So `h2h` keeps its sport mapping, the period keys map
  `_q1` to `_q3` and `_h1`, plus `_h2` for soccer, and a basketball `_q4` or `_h2` is left out.
- [x] 2.3 Read one ESPN NBA scoreboard month from the free endpoint and record whether each competitor carries
  `linescores` per period. Record how a game with overtime lists its periods.
  Result (NBA, March 2025): all 238 games carry `linescores` on both competitors, one entry per period with its
  `period` number. A game with overtime lists further entries from `period` 5, one per overtime (Cleveland 133,
  Portland 129: `[24, 18, 37, 40, 14]` and `[27, 27, 35, 30, 10]`). So `ot` is the sum of the entries after the fourth.

## 3. Sources supply scores, lines and formats

- [x] 3.1 Add `odds_format` to `BaseOddsSource`, with the conversion before validation. Make the odds schema exclude
  `*_line_<period>` columns from the prices and refuse prices not greater than one. Test the "Odds format" and "Odds
  schema markets" scenarios.
- [x] 3.2 Remove `derive_market_outcomes` and `sources/_utils.py`. Change football-data and the sample statistics to emit
  `home_score`, `away_score`, `home_score_regulation` and `home_score_1h`, and no outcome columns. Test the
  football-data and sample scenarios.
- [x] 3.3 Change football-data and the sample odds to the regulation moneyline and total names with
  `total_line_regulation`. Add the Asian handicap as spread prices with `spread_line_regulation`. Test the "Asian
  handicap with its line" scenario.
- [x] 3.4 Change the EuroLeague source to emit `home_score`, the quarters from `partials1` to `partials4` and `ot` from
  `extraPeriods`. Change NBA to emit the same from the ESPN line scores. Test both snapshot requirements, including two
  overtimes.
- [x] 3.5 Change `OddsApi` to map `h2h`, `h2h_3_way`, `totals`, `spreads` and the period keys by `sport_key`, with the
  lines from `point`, and add `spreads` to the default markets. Test the three Odds API market requirements.
- [x] 3.6 Regenerate `src/sportsbet/sources/data/*.csv.gz` and the recorded samples in `tests/sources/samples/` under
  the new columns, and check that the sample's match count, dates and scores are unchanged.

## 4. The dataloader settles

- [x] 4.1 Settle every `Y` target that `parse_market` accepts from the scores and the selected provider's latest line,
  and copy any other target from the statistics as before. Test "Known markets are settled", "Line markets settle
  against the selected odds" and the in-play refusal.
- [x] 4.2 Add the line columns of the selected provider to `X` at each odds moment the input horizon keeps. Test "Lines
  are features" and that the leakage tests still pass.
- [x] 4.3 Check that a dataloader of your own with custom markets (`home_goals`, `btts_yes`) extracts as before.

## 5. Evaluation uses the market model

- [x] 5.1 Replace `derive_complementary_events` and `OUTCOME_MARKETS` with `group_markets`, keeping `COMPLEMENTARY_EVENTS`
  as the override. Test both complementary-events scenarios and the custom-market scenario.
- [x] 5.2 Add `predict_void_share` to `BaseBettor`. Derive the win probability and the void share from the class
  probabilities in `ClassifierBettor`, and return a zero void share in `OddsComparisonBettor`. Scale only moneyline
  groups. Test "Predicted win probabilities", "Void shares" and "Classes".
- [x] 5.3 Change the value rule to `odds * win + void > 1` and the backtest's unit return to `compute_unit_returns`.
  Test "A likely push is worth less than a win" and "A push returns the stake".
- [x] 5.4 Re-record the England backtest constants. Every two-outcome number must match the current values exactly, and
  any that differs is a bug.

## 6. Surfaces and docs

- [x] 6.1 Update the MCP server's docstrings and examples to the new names. Check that the parity tests pass.
- [x] 6.2 Update the user guide, the examples, the agent guide and the README to the new names. Add a market vocabulary
  table and an old-to-new table to the user guide. Check that the strict docs build passes.

## Workflow follow-up

- Archive the change and sync its specs, then commit.
