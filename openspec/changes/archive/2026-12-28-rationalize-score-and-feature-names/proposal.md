# Proposal

## Why

The score and feature columns hide four traps. `points` is league points in soccer and points scored in basketball.
The period codes `1h`, `2q` and `3p` are bookmaker shorthand. The post-play `home_score` is the whole game in basketball
and the 90 minutes in soccer. Football-data and the sample source store the half-time score twice, as the in-play
`home_score` at 45 minutes and as the post-play `home_score_1h`.

## What Changes

- **BREAKING** The periods are renamed: `1h` and `2h` become `first_half` and `second_half`, `1q` to `4q` become
  `first_quarter` to `fourth_quarter`, `1p` to `3p` become `first_period` to `third_period`, and `ot` becomes
  `overtime`. `regulation` and `game` stay. Every market and score column follows, such as `moneyline_home_first_half`
  and `home_score_first_quarter`.
- **BREAKING** The form features use one name for one thing across sports. Goals and points scored become `score_for`
  and `score_against`, soccer's `points` becomes `league_points`, and its adjusted features become `adj_league_points`,
  `adj_score_for` and `adj_score_against`. Basketball keeps `wins`. So `home_points_avg` becomes
  `home_league_points_avg`, `home_goals_for_avg` becomes `home_score_for_avg`, and `home_points_for_avg` becomes
  `home_score_for_avg`.
- The post-play `home_score` and `away_score` are the final score of the whole match, overtime and extra time
  included, in every source. Football-data and the sample source read league matches, which have no extra time.
- **BREAKING** A period score sits on the row of the moment the period ends. Football-data and the sample source no
  longer carry `home_score_1h` on the post-play row, and the dataloader settles a first-half market at a post-play
  target from the score of the in-play row at 45 minutes.
- The bundled sample files are rewritten with the new feature names and without the post-play first-half columns.

## Capabilities

### New Capabilities

### Modified Capabilities

- `core/markets`: the period names, the derived periods and the complementary groups use the new names.
- `dataloaders/data-extraction`: a post-play target settles a period that ends earlier from the in-play row at its end.
- `sources/source-contract`: a period score sits on the row of the moment it ends, and the post-play score is the
  whole match.
- `sources/football-data`: the new feature names, the whole-match post-play score, and no post-play first half.
- `sources/sample`: the new feature names and no post-play first half.
- `sources/nba`, `sources/euroleague`: the new quarter, overtime and feature names.
- `sources/odds-api`: the vendor period suffixes map to the new period names.

## Impact

- Code: `core/_markets.py`, `dataloaders/_dataloader.py`, `sources/_common/_football_data.py`,
  `sources/_common/_basketball.py`, `sources/_stats/_nba.py`, `sources/_stats/_euroleague.py`,
  `sources/_stats/_sample.py`, `sources/_odds/_odds_api.py`, and the sample files in `sources/data/`.
- Tests: the markets, dataloader, bettor, backtest, football-data, sample, NBA, EuroLeague and Odds API tests, and the
  shared fixtures in `tests/conftest.py`.
- Docs: the dataloader, bettor and betting-moment pages, and the source example pages.
- Callers: every market name with a period other than `regulation` or `game`, and every form feature name, changes.
  No alias keeps the old names.
- GitHub issue: #165.
