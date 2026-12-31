# Tasks

## 1. Market model

- [ ] 1.1 Write the failing tests in `tests/core/test_markets.py` for "Market names", "Parsing market names",
  "Complementary groups", "Implied probabilities" and the four settlement requirements: a side of several words, the
  refused half-time/full-time period, the correct score order and refusal, the double chance and correct score
  probabilities, and each kind's settlement. Verify they fail.
- [ ] 1.2 In `src/sportsbet/core/_markets.py`, add the four kinds and their sides, the correct score pattern and the
  mapping of each kind to its winning sides. Match sides of several words in `parse_market`, settle each kind in
  `settle_markets`, order the groups in `group_markets` and scale them in `compute_implied_probabilities`. Update the
  docstrings and their examples. Verify the tests of 1.1 and the existing market tests pass.

## 2. Bettors

- [ ] 2.1 Write the failing tests in `tests/evaluation/test_bettor.py` for "Predicted win probabilities": a double
  chance group summing to two and a correct score group left as predicted. Verify they fail.
- [ ] 2.2 In `src/sportsbet/evaluation/_bettor.py`, scale a fully selected group in `_normalize_proba` by the number of
  its winning sides from `core`, and leave a correct score group unscaled. Verify the tests of 2.1 and the existing
  bettor tests pass.

## 3. Dataloader

- [ ] 3.1 Write the failing tests in `tests/dataloaders/test_dataloader.py` for "Half-time/full-time markets are
  settled post play": the post-play target, the in-play refusal and both teams to score in play, with sources of the
  test's own. Verify they fail.
- [ ] 3.2 In `src/sportsbet/dataloaders/_dataloader.py`, refuse a half-time/full-time market at an in-play target with
  a message naming it. Verify the tests of 3.1 and the existing dataloader tests pass.

## 4. Documentation

- [ ] 4.1 In the Markets section of `docs/overview/user_guide/dataloader.md`, add the four kinds to the kinds table
  with their sides and example names, and say a column such as `btts_yes` is still copied. In
  `docs/overview/user_guide/bettor.md`, say how the groups of the new kinds are scaled. Verify with
  `env -u ODDS_API_KEY DISABLE_MKDOCS_2_WARNING=true pdm run properdocs build --strict`.

## 5. Gate

- [ ] 5.1 Run the full gate in order: formatting twice, `pdm run checks`, the strict docs build, then
  `env -u ODDS_API_KEY pdm run tests`, reading each verdict from the nox session summary lines on 3.12, 3.13 and 3.14.

## Workflow follow-up

- Apply after `team-total-markets` is archived, then archive this change, commit it and close the issue with a comment
  naming the commit.
