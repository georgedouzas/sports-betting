# Proposal

## Why

Placing a bet is the caller's job, not the library's. The constitution's Library rule keeps an interactive loop, a
long-lived session and a credential with the caller, and the execution package holds all three: it waits and polls
until kickoff, logs in to a bookmaker's site, and reads the secrets a venue names. The library also cannot supply the
part that matters, because every user has to write the venue for their own bookmaker. That leaves a contract, a
Playwright wrapper and an orchestration loop that the tests can only prove against fakes. Change 008 shipped broken for
exactly that reason, and its rebuild is waiting on a manual bet with real money as its only real check.

The library's value is the data, the models and the backtest. It ends at the value bets a fitted bettor finds, and the
caller decides how and where to place them.

## What Changes

- **BREAKING** The `sportsbet.execution` package is removed: `BaseVenue`, `BaseBrowserVenue`, `BrowserSession`,
  `BetIdentity`, `PlacementIntent`, `PlacementReceipt`, `PlacementStatus`, `build_venue`, `decide_bet`,
  `execute_event`, `find_betting_moment`, the run record, the ledger and the credential helpers.
- **BREAKING** The `ExecutionError`, `CancellationUnsupportedError`, `VenueBlockedError` and `CredentialError`
  exceptions leave `sportsbet.core`. `BuildError` and `NotExtractedError` stay.
- **BREAKING** The `sportsbet execution` command group is removed with all its commands, `venue`, `run`, `markets`,
  `balance`, `status`, `cancel` and `page read`/`page act`.
- **BREAKING** The MCP server loses its execution and browser tools: `execution_venue_info`,
  `execution_authenticate`, `execution_read_balance`, `execution_list_markets`, `execution_read_status`,
  `execution_cancel`, `execution_run`, `browser_navigate`, `browser_snapshot`, `browser_click`, `browser_type` and
  `browser_select`. It keeps its eight data and model tools.
- **BREAKING** The `execution` optional extra and its `playwright` dependency are removed.
- `bettor.bet(X, O)`, `sportsbet evaluation bet` and the MCP `bet` tool stay as they are. They remain where the library
  hands off to the caller.
- The unfinished `rebuild-single-event-execution` change is deleted rather than archived, since none of it will ship.
- The constitution's Project Profile drops the `execution` layer, the `build_venue` builder and the four exceptions,
  which is a MAJOR amendment to 14.0.0. `openspec/config.yaml` stops describing the library as placing bets.
- The documentation drops the execution guide and the execution sections of the README, the CLI page and the agents
  page. The changelog records each breaking change.

## Non-goals

- Staking strategies for the backtest, such as fixed, Kelly, or a strategy class the user writes. They are the
  natural next change and get their own proposal.
- Any change to the dataloaders, the sources or the bettors' behaviour.
- A replacement for execution, such as an example venue or a placement recipe in the docs.
- Removing the command line. `remove-cli` does that next, written against the specs as this change leaves them.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `execution/event-run`: removed in full. No requirement of it survives.
- `execution/venue-contract`: removed in full. No requirement of it survives.
- `interfaces/cli`: the top group holds `dataloader` and `evaluation` only, and the execution requirements are
  removed.
- `interfaces/mcp-server`: the tool set is the eight data and model tools, and the execution and browser requirements
  are removed.

## Impact

- Code: `src/sportsbet/execution/` is deleted. `src/sportsbet/cli/_execution.py` is deleted, and `_cli.py` and
  `_building.py` drop their execution references. `src/sportsbet/mcp/_server.py` drops the execution and browser tools
  and their helpers. `src/sportsbet/core/_errors.py` and `core/__init__.py` drop the four exceptions.
  `src/sportsbet/__init__.py` drops the execution line from its overview.
- Tests: `tests/execution/` and `tests/cli/test_execution.py` are deleted. `tests/conftest.py` loses `FakeVenue`.
  `tests/mcp/test_mcp.py`, `tests/cli/test_parity.py` and `tests/mcp/test_parity_surfaces.py` drop the execution cases.
- Build: `pyproject.toml` drops the `execution` extra, and `pdm.lock` is regenerated. `noxfile.py` and
  `.github/workflows/ci.yml` stop installing the extra and the Playwright browser.
- Docs: `docs/overview/user_guide/execution.md` is deleted and removed from the `properdocs.yml` navigation.
  `docs/overview/user_guide/index.md`, `docs/interfaces/cli.md`, `docs/interfaces/agents.md` and `README.md` are
  updated.
- Governance: `openspec/constitution.md` goes to 14.0.0, and `openspec/config.yaml` is updated.
- Users: anyone on 0.15.x who imports `sportsbet.execution`, catches one of the four exceptions, or installs the
  `execution` extra must change their code. The version computed from the breaking commits signals it.
