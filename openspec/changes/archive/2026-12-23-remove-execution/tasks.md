# Tasks

The change ends green on `pdm run formatting`, `pdm run checks`, `pdm run docs build` and `pdm run tests`, read from
the nox session summary lines, with `tests-3.12`, `tests-3.13` and `tests-3.14` among them and the docs build run with
no secret set. Commits follow the angular convention and carry no `Co-Authored-By` trailer.

## 1. Governance

- [x] 1.1 Amend `openspec/constitution.md` to 14.0.0 (design D6). In the Project Profile, the package layering drops
  `execution`, the builders drop `build_venue`, and the named exceptions are `BuildError` and `NotExtractedError` only,
  with the sentence about the four execution exceptions removed. Add a Sync Impact Report entry at the top that names
  the MAJOR bump, the rationale, and the modified Project Profile bullets, and update the version line at the bottom.
  Verify that no line exceeds 120 characters and that grep finds `execution`, `build_venue`, `ExecutionError` and
  `CredentialError` only in the report history.
- [x] 1.2 In `openspec/config.yaml`, describe the library as stopping at the value bets rather than placing them, drop
  `execution` from the layers, and name the constitution version as 14.0.0. Verify that `openspec context --json`
  still resolves the root.
- [x] 1.3 Commit 1.1 and 1.2 as `docs: amend constitution to v14.0.0 (remove the execution layer)`. Verify with
  `git show --stat` that the commit touches only those two files.

## 2. Removal

The tasks in this group land as one commit (design D7). Run each task's own check as it goes, and the full gate at 2.7.

- [x] 2.1 Delete `src/sportsbet/execution/`. Remove `ExecutionError`, `CancellationUnsupportedError`,
  `VenueBlockedError` and `CredentialError` from `core/_errors.py` and `core/__init__.py`, and the execution line from
  the overview in `src/sportsbet/__init__.py`. Delete `tests/execution/` and the `FakeVenue` fixture and its imports
  in `tests/conftest.py`. Verify that `python -c "import sportsbet.execution"` raises `ModuleNotFoundError`, and that
  `pytest tests/core tests/evaluation` passes.
- [x] 2.2 Delete `src/sportsbet/cli/_execution.py`. In `cli/_cli.py`, register only `dataloader` and `evaluation` and
  drop `execution` from the group help. In `cli/_building.py`, catch `BuildError` and `ValueError` only. Delete
  `tests/cli/test_execution.py` and the execution tests in `tests/cli/test_parity.py`. Add no new CLI test, since
  `remove-cli` deletes the command line next. Verify that `pytest tests/cli` passes and that `sportsbet --help` lists
  only `dataloader` and `evaluation`.
- [x] 2.3 In `src/sportsbet/mcp/_server.py`, remove the twelve `execution_*` and `browser_*` tools, `_load_venue`,
  `_run_event`, `_open_session`, `SESSIONS` and the execution imports. Update `tests/mcp/test_mcp.py` to expect the
  eight tools of `interfaces/mcp-server` and to check that no tool name starts with `execution_` or `browser_`. Remove
  the execution pairs, the `venue_ref` mapping and `test_execution_run_reaches_every_run_parameter` from
  `tests/mcp/test_parity_surfaces.py`. Verify that `pytest tests/mcp` passes.
- [x] 2.4 In `pyproject.toml`, remove the `execution` extra. Regenerate the lock with `pdm lock --update-reuse` (design
  D8). In `noxfile.py`, install only `-G mcp` and drop the Playwright browser install. In `.github/workflows/ci.yml`,
  drop `-G execution` and the browser install step. Verify that `pdm lock --check` passes, that `git diff pdm.lock`
  removes `playwright` and changes no other pin, and that grep finds no `playwright` in the build files.
- [x] 2.5 Delete `docs/overview/user_guide/execution.md` and its entry in the `properdocs.yml` navigation. Remove the
  execution paragraphs from `docs/overview/user_guide/index.md`, `docs/interfaces/cli.md` and
  `docs/interfaces/agents.md`, including the execution tool table and the `[execution]` link. Replace the README's
  `Execution` and `Execution dependencies` sections with one sentence saying the library returns the value bets and the
  caller places them. Verify that `pdm run docs build` succeeds in strict mode with no secret set.
- [x] 2.6 Grep `src`, `tests`, `docs`, `README.md`, `pyproject.toml`, `noxfile.py`, `properdocs.yml` and
  `.github/` for `execution`, `venue`, `playwright`, `ExecutionError`, `CancellationUnsupportedError`,
  `VenueBlockedError` and `CredentialError`. Verify that the only hits are the `execution` of `n_jobs` in
  `evaluation/_model_selection.py` and the `venue` keys of the recorded EuroLeague sample.
- [x] 2.7 Run the full gate in order. Verify the summary lines read `successful` for every session, and that the
  coverage of `cli` and `mcp` is no lower than before the change.
- [x] 2.8 Commit 2.1 to 2.6 as `feat!: remove bet execution, which is the caller's responsibility`, with a
  `BREAKING CHANGE` footer that names the `sportsbet.execution` package, the four exceptions, the `sportsbet execution`
  command group, the twelve MCP tools and the `execution` extra. Verify with `git show --stat`.

## 3. The rebuild change

- [x] 3.1 Delete `openspec/changes/rebuild-single-event-execution/` (design D4) and commit it as
  `chore: drop the unfinished execution rebuild, superseded by remove-execution`. Verify that `openspec list` shows
  only `remove-execution` and `verify-basketball-sources`.

## Workflow follow-up

- Archive this change once it is reviewed and merged.
- After the archive, delete `openspec/specs/execution/` and rewrite the Purpose of
  `openspec/specs/interfaces/cli/spec.md` to name only the `dataloader` and `evaluation` groups (design D5). Verify
  with `openspec validate --specs --strict`.
- Propose the staking strategies for the backtest (fixed, Kelly, and a strategy class the user writes) as their own
  change.
