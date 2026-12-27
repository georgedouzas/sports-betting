# Proposal

## Why

A caller cannot learn up front which values a `param_grid` may select. A source with a catalogue answers only through
`get_items()`, whose items the caller then has to read, and `OddsApi` holds no catalogue, so its leagues sit in a
private mapping. Leaving a key out of a grid also means two things today: every value for most sources, and the closing
price, or the live odds alone, for `OddsApi`. That makes a partial `OddsApi` grid either surprising or, read
consistently, a large spend of credits.

## What Changes

- `BaseSource.get_all_params()` returns the params a source can list, as a list of dictionaries, in the manner of
  `list(ParameterGrid(...))`. By default it is the distinct `params` of `get_items()`, so a source with a catalogue
  needs no code.
- `BaseSource.required_params`, a `ClassVar` defaulting to `[]`, names the keys every dictionary of a grid must name.
  A grid leaving one out, or no grid at all, raises `ValueError` naming the missing keys before any request. A key that
  is not required keeps its meaning when left out: every value.
- **BREAKING** `OddsApi` requires `league`, `division`, `year`, `date`, `event_status` and `event_time`:
  - The closing-price default is removed. A caller names `event_status: ['preplay'], event_time: [0]` for it.
  - A grid without `date` raises instead of giving the live odds alone. The live item of a season still comes with
    every grid naming it.
  - `get_data()` with no items raises, since `get_items()` without a grid lacks the required keys.
- `OddsApi.get_all_params()` returns each league it maps, with each `year` from that of `HISTORICAL_START` to the year
  after now, without a request. It lists only keys whose values it knows in full, so not `date` and not the moments.
- `DataLoader` names every required key of its odds source. A season without matches gets no odds grid, and a season
  whose statistics carry no priced moment is priced at the closing price, `preplay` at 0.
- The MCP tool `available_params` reads `get_all_params()` of the statistics source.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/source-contract`: sources list their params and declare the keys a grid must name.
- `sources/odds-api`: the grid must name every key, the closing-price default and the live-only grid go, and the
  source lists its seasons.
- `dataloaders/data-extraction`: the odds grid skips seasons without matches and prices the closing price when no
  moment is priced.

## Impact

- Code: `src/sportsbet/sources/_base.py`, `src/sportsbet/sources/_odds/_odds_api.py`,
  `src/sportsbet/dataloaders/_dataloader.py`, `src/sportsbet/mcp/_server.py`.
- Tests: `tests/sources/test_base.py`, `tests/sources/odds/test_odds_api.py`, `tests/dataloaders/test_dataloader.py`,
  the MCP tests.
- Docs: `docs/overview/user_guide/sources.md`, `docs/overview/user_guide/dataloader.md`, the `OddsApi` example.
- API: a caller of `OddsApi` must name the kick-offs and the moments. Callers through the `DataLoader` and the MCP
  server change nothing.
