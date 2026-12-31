# Tasks

## 1. Market model

- [ ] 1.1 Write the failing tests in `tests/core/test_markets.py` for "Weighted counts": booking points of a match,
  only the periods every count carries, a missing count and a weight that is not a number. Verify they fail.
- [ ] 1.2 In `src/sportsbet/core/_markets.py`, add `weigh_counts` with its docstring and a runnable example, and
  re-export it from `src/sportsbet/core/__init__.py`. Verify the tests of 1.1 and the doctests pass.

## 2. Dataloader

- [ ] 2.1 Write the failing tests in `tests/dataloaders/test_dataloader.py` for "Weighted statistics": booking points
  post play, cards in play, a count nobody carries and a statistic the source already carries, with sources of the
  test's own. Verify they fail.
- [ ] 2.2 In `src/sportsbet/dataloaders/_dataloader.py`, add the `weighted_statistics` parameter, documented under
  `Args`, check it at extraction and add the weighted counts to the validated snapshots with `weigh_counts`. Verify
  the tests of 2.1, the save and load tests and the existing dataloader tests pass.

## 3. MCP server

- [ ] 3.1 Write the failing tests in `tests/mcp/` for "Data selection arguments" and "Build a dataloader from source
  names" with `weighted_statistics`. Verify they and the parity test fail.
- [ ] 3.2 In `src/sportsbet/mcp/_builders.py` and `src/sportsbet/mcp/_server.py`, take `weighted_statistics` in
  `build_dataloader` and the four data tools and pass it to the `DataLoader`. Verify the tests of 3.1 and the parity
  test pass.

## 4. Documentation

- [ ] 4.1 In `docs/overview/user_guide/dataloader.md`, add a "Weighted counts" section after "Markets on other counts"
  with an executed example that weighs a small frame of card counts with `weigh_counts`, the `weighted_statistics`
  parameter, and the caveat on second yellow cards. Verify with
  `env -u ODDS_API_KEY DISABLE_MKDOCS_2_WARNING=true pdm run properdocs build --strict`.

## 5. Gate

- [ ] 5.1 Run the full gate in order: formatting twice, `pdm run checks`, the strict docs build, then
  `env -u ODDS_API_KEY pdm run tests`, reading each verdict from the nox session summary lines on 3.12, 3.13 and 3.14.

## Workflow follow-up

- Archive the change, commit it and close the issue with a comment naming the commit.
