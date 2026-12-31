# Tasks

## 1. Staking

- [ ] 1.1 Write the failing tests in `tests/evaluation/test_staking.py` for "ConstrainedStaking", "ConstrainedStaking
  parameters", "The wrapped strategy keeps the staking contract" and "Constraints are tunable". Verify they fail.
- [ ] 1.2 Move `_check_stakes` from `src/sportsbet/evaluation/_bettor.py` into `src/sportsbet/evaluation/_staking.py`
  as a private function, and call it from the bettor. Verify the existing bettor and staking tests pass.
- [ ] 1.3 Add `ConstrainedStaking` to `src/sportsbet/evaluation/_staking.py`, with its docstring and a doctest, and
  re-export it from `sportsbet.evaluation`. Verify the tests of 1.1 pass.

## 2. MCP server

- [ ] 2.1 Write the failing test in `tests/mcp/test_builders.py` for "A bettor with constrained stakes". Verify it fails.
- [ ] 2.2 Add `ConstrainedStaking` to `_build_bettor_namespace` in `src/sportsbet/mcp/_builders.py`, and name it in
  the `build_bettor` docstring. Verify the MCP tests pass.

## 3. Documentation

- [ ] 3.1 In the Staking section of `docs/overview/user_guide/bettor.md`, describe `ConstrainedStaking` and its order,
  and add a constrained Kelly strategy to the comparison example. Verify with
  `env -u ODDS_API_KEY DISABLE_MKDOCS_2_WARNING=true pdm run properdocs build --strict`.

## 4. Gate

- [ ] 4.1 Run the full gate in order: formatting twice, `pdm run checks`, the strict docs build, then
  `env -u ODDS_API_KEY pdm run tests`, reading each verdict from the nox session summary lines on 3.12, 3.13 and 3.14.
