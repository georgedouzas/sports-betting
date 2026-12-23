# Design

## Context

See proposal.md, Why, for the motivation. The state that shapes the approach:

- `src/sportsbet/cli/` is seven modules, about 560 lines once `remove-execution` has deleted `_execution.py`.
  `src/sportsbet/__main__.py` runs it for `python -m sportsbet`.
- Nothing outside `cli` imports `click`, `rich` or `sportsbet.cli`. The MCP server builds its work from
  `build_dataloader`, `load_dataloader`, `build_bettor`, `load_bettor`, `save_bettor` and `backtest`, so it stands on
  the library alone.
- Two parity tests hold the surfaces in step today. `tests/cli/test_parity.py` checks that the commands reach the
  Python API's parameters. `tests/mcp/test_parity_surfaces.py` checks that the tools reach the commands' options, and it
  also holds the tests that the tools choose the moment, reuse saved data and never take a secret.
- The constitution's Library rule requires a parity test wherever a project has several delivery surfaces. The Python
  API and the MCP server are still two.
- `docs/interfaces/cli.md` renders the command reference with the `mkdocs-click` plugin, which `properdocs.yml` loads.

## Goals / Non-Goals

**Goals:**

- The MCP server is held to the Python API as strictly as the command line was, so removing the middle surface loses
  no parity check.
- Nothing outside the changelog and the archived changes names the `sportsbet` command, `click`, `rich` or
  `mkdocs-click`.

**Non-Goals:**

- Changing the MCP server's code. Only its parity test and its spec change.

## Decisions

### D1. Apply after `remove-execution`

Both changes edit `interfaces/mcp-server`, and `remove-execution` modifies the CLI requirements this change removes.
This change's deltas name the requirements as `remove-execution` leaves them, so it is archived second. Implementing it
second also means `remove-execution` deletes `cli/_execution.py` and its tests, and this change deletes what is left.

- Alternative considered: fold the CLI removal into `remove-execution`. The two have different reasons and different
  migrations for a user, and a changelog entry per removal reads more clearly.

### D2. The MCP parity test checks the Python API directly

`tests/mcp/test_parity_surfaces.py` stops reading the `click` commands. It reads each tool's input schema and the
`inspect.signature` of the API it wraps, with the same exemptions and the same `odds_` renames
`tests/cli/test_parity.py` used, as the new "Surface parity with the Python API" requirement states. The tests on the
moment arguments, saved artifacts and secrets stay as they are, since they check the tools alone.

- Alternative considered: compare each tool with the command line's former option lists, frozen in the test. A frozen
  list stops watching the API, which is the drift the parity rule exists to catch.

### D3. Amend the constitution to 15.0.0

The Project Profile names the CLI as a delivery surface, `cli` as a surface layer, and `click` and `rich` as core
dependencies. Removing a surface removes rules, which the Versioning section marks MAJOR. The body's generic examples,
which mention "a command line" beside "a server" in the Library rule and "a command" in the Docstrings rule, stay as
they are, since the body is repo-agnostic. The amendment is its own `docs:` commit before the removal commit.

### D4. One removal commit

The package, its tests, the script entry, the dependencies and the docs page depend on each other, so they land in one
`feat!:` commit with a `BREAKING CHANGE` footer naming the `sportsbet` command, `python -m sportsbet`,
`sportsbet.cli`, and the dropped `click` and `rich` dependencies. `pdm lock --update-reuse` regenerates the lock
without upgrading unrelated packages.

### D5. Edit the MCP spec's Purpose at archive

The `interfaces/mcp-server` Purpose says each tool takes "what the matching `sportsbet` command takes". A delta cannot
change a Purpose, so the archive step rewrites it to say each tool takes what the matching Python API takes, and
deletes `openspec/specs/interfaces/cli/`, which the archive leaves with no requirements.

## Risks / Trade-offs

- [A user's shell script calls `sportsbet`] → The changelog names the removal, and the README shows the same workflow
  in Python and through the MCP server.
- [Removing `rich` breaks something that used it transitively] → Nothing in `src` imports it outside `cli`. The full
  gate on a fresh environment, after the lock is regenerated, proves nothing else needed it.
- [The MCP parity test misses a parameter the CLI test caught] → D2 carries over every API callable and exemption from
  `tests/cli/test_parity.py`. The tests are checked by adding a parameter to `extract_train_data` on a scratch branch
  and seeing the test fail.

## Migration Plan

1. Implement and archive `remove-execution`.
2. Amend the constitution and the config.
3. Remove the package, tests, dependencies and docs in one commit, and run the full gate.
4. Archive, then delete `openspec/specs/interfaces/cli/` and rewrite the MCP spec's Purpose.

Rollback is a revert of the removal commit.
