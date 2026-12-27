# Proposal

## Why

The source classes are named for their vendor and their kind in three different ways: `FootballDataStats`,
`SampleSoccerOdds` and `OddsApi`. Nothing in a name says the class is a source, and `OddsApi` does not even say it
carries odds. The names a source goes by also disagree: `FootballDataStats` has the `name` `football_data`, but the MCP
server calls it `football-data`, and `EuroLeagueStats` is `euroleague`. One pattern, `<Vendor><Kind>Source`, with the
`name` its vendor part in snake case and used everywhere, makes every source read as one.

## What Changes

- **BREAKING** Every source class, shipped, in the tests, or in the docs and examples, is named
  `<Vendor><Kind>Source`, with no alias for an old name:
  - `SampleSoccerStats` becomes `SampleSoccerStatsSource`, and `SampleSoccerOdds` becomes `SampleSoccerOddsSource`.
  - `FootballDataStats` becomes `FootballDataStatsSource`, and `FootballDataOdds` becomes `FootballDataOddsSource`.
  - `NBAStats` becomes `NBAStatsSource`, and `EuroLeagueStats` becomes `EuroLeagueStatsSource`.
  - `OddsApi` becomes `OddsApiOddsSource`.
  - The test doubles follow, such as `_FrameStats` becoming `_FrameStatsSource` and `_RecordingOdds` becoming
    `_RecordingOddsSource`, and so do the documented examples, such as `MyStats` becoming `MyStatsSource`.
- **BREAKING** A source's `name` is its class name without `StatsSource` or `OddsSource`, in snake case:
  `sample_soccer`, `football_data`, `nba`, `euro_league` and `odds_api`. Only `euroleague` changes.
- **BREAKING** The MCP server and its builders name the sources by their `name`: `football_data`, `euro_league`, `nba`
  and `odds_api`, instead of `football-data`, `euroleague` and `odds-api`.
- Every mention of the old names in the code, tests, docs, examples, README, main specs and constitution is renamed.
- The constitution gains the naming rule for a source class and its `name`, a MINOR amendment to 16.1.0.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `sources/source-contract`: a source class is named for its vendor and its kind, and its `name` is its vendor part.
- `interfaces/mcp-server`: the tools name the sources by their `name`.

## Impact

- Code: `src/sportsbet/sources` and its exports, and the modules that import the sources in `dataloaders`,
  `evaluation` and `mcp`, where `STATS_SOURCES` and `ODDS_SOURCES` are keyed by `name`.
- Tests, docs, examples and `README.md`: every use of the old names, the test doubles and example classes included.
- Main specs and the constitution: their mentions of the old names, renamed as they stand.
- API: every import of a source changes, an MCP client passes `football_data` instead of `football-data`, and a
  dataloader pickled with an old class cannot be loaded.
