# Tasks

## 1. Market model

- [ ] 1.1 Write the failing tests in `tests/core/test_markets.py` for "Market names", "Market statistics", "Statistic
  lines", "Complementary groups" and "Team total settlement": a team total parsed, the longest kind winning, the team
  total lines, the separate groups, and the soccer, push and corners settlements. Verify they fail.
- [ ] 1.2 In `src/sportsbet/core/_markets.py`, add `home_total` and `away_total` to `MARKET_KINDS` and `LINE_KINDS`,
  match the kind against the vocabulary longest first in `parse_market` and `is_line`, and settle a team total on its
  side's count in `_settle_line`. Update the docstrings and their examples. Verify the tests of 1.1 and the existing
  market tests pass.

## 2. Dataloader and bettors

- [ ] 2.1 Write tests in `tests/dataloaders/test_dataloader.py` for a home team total settled post play and in play,
  with sources of the test's own, and in `tests/evaluation/test_bettor.py` for a team total group taken as a line
  group. Verify they pass with no change to the dataloader or the bettors, and fix what fails at its source.

## 3. Documentation

- [ ] 3.1 In the Markets section of `docs/overview/user_guide/dataloader.md`, add the team total kinds to the kinds
  table, with their lines and an example name on a statistic. Verify with
  `env -u ODDS_API_KEY DISABLE_MKDOCS_2_WARNING=true pdm run properdocs build --strict`.

## 4. Gate

- [ ] 4.1 Run the full gate in order: formatting twice, `pdm run checks`, the strict docs build, then
  `env -u ODDS_API_KEY pdm run tests`, reading each verdict from the nox session summary lines on 3.12, 3.13 and 3.14.

## Workflow follow-up

- Archive the change, commit it with a `BREAKING CHANGE` footer for the statistic names ending in `home` or `away`,
  and close the issue with a comment naming the commit.
