# Tasks

Start only once `remove-execution` is implemented and archived (design D1). The change ends green on
`pdm run formatting`, `pdm run checks`, `pdm run docs build` and `pdm run tests`, read from the nox session summary
lines, with `tests-3.12`, `tests-3.13` and `tests-3.14` among them and the docs build run with no secret set. Commits
follow the angular convention and carry no `Co-Authored-By` trailer.

## 1. Governance

- [x] 1.1 Amend `openspec/constitution.md` to 15.0.0 (design D3). In the Project Profile, the delivery surfaces are the
  Python API and the MCP server (`sportsbet-mcp`), the layering ends at the surface `mcp`, and the core dependencies
  drop `click` and `rich`. Add a Sync Impact Report entry at the top and update the version line at the bottom. Verify
  that no line exceeds 120 characters and that the Profile no longer names `cli`, `click`, `rich` or `sportsbet`
  as a command.
- [x] 1.2 In `openspec/config.yaml`, drop the `sportsbet` command line from the delivery surfaces and the `cli` layer,
  and name the constitution version as 15.0.0. Verify that `openspec context --json` still resolves the root.
- [x] 1.3 Commit 1.1 and 1.2 as `docs: amend constitution to v15.0.0 (remove the command line surface)`. Verify with
  `git show --stat` that the commit touches only those two files.

## 2. Removal

The tasks in this group land as one commit (design D4).

- [x] 2.1 Rewrite `tests/mcp/test_parity_surfaces.py` to compare each tool's input schema with the signature of the
  Python API it wraps, as the requirement "Surface parity with the Python API" of `interfaces/mcp-server` states,
  carrying over every callable, exemption and `odds_` rename from `tests/cli/test_parity.py` (design D2). Keep the
  moment, reuse and secret tests. Verify that `pytest tests/mcp` passes, and that adding a parameter to
  `extract_train_data` on a scratch branch makes the new test fail and name it.
- [x] 2.2 Delete `src/sportsbet/cli/`, `src/sportsbet/__main__.py` and `tests/cli/`. In `pyproject.toml`, remove the
  `sportsbet` script, `click` and `rich` from the dependencies, and `mkdocs-click` from the docs group. Regenerate the
  lock with `pdm lock --update-reuse`. Verify that `pdm lock --check` passes, that `git diff pdm.lock` changes no pin
  other than the removed packages and what only they needed, and that `python -m sportsbet` fails with no module
  `sportsbet.__main__`.
- [x] 2.3 Delete `docs/interfaces/cli.md`, its `properdocs.yml` navigation entry and the `mkdocs-click` plugin entry.
  Replace the README's `CLI` section with the same workflow through the MCP server, or drop it where the Python
  section already shows it. Update `src/sportsbet/__init__.py` and any docs page that mentions the command line. Verify
  that `pdm run docs build` succeeds in strict mode with no secret set.
- [x] 2.4 Grep `src`, `tests`, `docs`, `README.md`, `CONTRIBUTING.md`, `pyproject.toml`, `noxfile.py`,
  `properdocs.yml` and `.github/` for `sportsbet.cli`, `click`, `rich`, `mkdocs-click`, `python -m sportsbet` and a
  `sportsbet` command followed by a space. Verify that nothing is left except `sportsbet-mcp`.
- [x] 2.5 Run the full gate in order. Verify the summary lines read `successful` for every session.
- [x] 2.6 Commit 2.1 to 2.4 as `feat!: remove the command line, keeping the Python API and the MCP server`, with a
  `BREAKING CHANGE` footer that names the `sportsbet` command, `python -m sportsbet`, `sportsbet.cli`, and the dropped
  `click` and `rich` dependencies. Verify with `git show --stat`.

## Workflow follow-up

- Archive this change once it is reviewed and merged.
- After the archive, delete `openspec/specs/interfaces/cli/` and rewrite the Purpose of
  `openspec/specs/interfaces/mcp-server/spec.md` to say each tool takes what the matching Python API takes (design D5).
  Verify with `openspec validate --specs --strict`.
