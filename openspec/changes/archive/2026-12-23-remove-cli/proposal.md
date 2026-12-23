# Proposal

## Why

The library keeps two delivery surfaces: the Python API for code and notebooks, and the MCP server for agents. The
`sportsbet` command line is a third surface that adds no capability the other two lack. It still costs as much as
they do. Every parameter added to the API has to reach it too, which the parity tests enforce. It holds presentation
logic of its own, such as console tables, a pager, and CSV files written under `-o`. It also puts `click` and `rich`
in every install, including installs that never open a terminal.

## What Changes

- **BREAKING** The `sportsbet` console command, `python -m sportsbet` and the `sportsbet.cli` package are removed, with
  all their command groups: `dataloader` and `evaluation`.
- **BREAKING** `click` and `rich` leave the core dependencies. `mkdocs-click` leaves the docs dependencies.
- The MCP server stays as it is, with the same eight tools and arguments.
- The MCP parity rule now compares the tools with the Python API rather than with the commands. Each tool reaches every
  parameter of the API it wraps, with the same exceptions the command line had.
- The constitution's Project Profile names the Python API and the MCP server as the only delivery surfaces, drops the
  `cli` layer, and drops `click` and `rich` from the core dependencies. This is a MAJOR amendment to 15.0.0.
- The docs drop the CLI page and the README's CLI section. The changelog records the breaking changes.

## Non-goals

- Changing any MCP tool's name, arguments or result.
- A replacement command line, such as a script entry point that starts the MCP server for a terminal user.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `interfaces/cli`: removed in full. No requirement of it survives.
- `interfaces/mcp-server`: the parity requirement compares the tools with the Python API instead of the command line.

## Impact

- Ordering: this change is written against the specs as `remove-execution` leaves them, so it is applied and archived
  after `remove-execution`.
- Code: `src/sportsbet/cli/` and `src/sportsbet/__main__.py` are deleted. `pyproject.toml` drops the `sportsbet`
  script, `click`, `rich` and `mkdocs-click`, and `pdm.lock` is regenerated.
- Tests: `tests/cli/` is deleted. `tests/mcp/test_parity_surfaces.py` compares the tools with the Python API, and takes
  over the API parity checks `tests/cli/test_parity.py` made.
- Docs: `docs/interfaces/cli.md` and its `properdocs.yml` entry are deleted. `README.md` loses its CLI section. Any page
  that shows a `sportsbet` command shows the Python or MCP form instead.
- Governance: `openspec/constitution.md` goes to 15.0.0, and `openspec/config.yaml` stops naming the command line.
- Users: anyone who runs `sportsbet` from a shell or a script moves to the Python API or the MCP server.
