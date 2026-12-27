# Design

## Context

`sportsbet.sources` exports seven concrete sources, named `FootballDataStats`, `FootballDataOdds`,
`SampleSoccerStats`, `SampleSoccerOdds`, `NBAStats`, `EuroLeagueStats` and `OddsApi`. The names appear in about sixty
files: the source modules and their exports, the `dataloaders`, `evaluation` and `mcp` modules that import them, the
tests, the docs and examples, the README, nine main specs and the constitution. The tests define their own sources,
`_FrameStats`, `_FrameOdds`, `_FeedStats`, `_Stats`, `_Odds`, `_ItemsOnly`, `_AmericanOdds`, `_RecordingOdds` and
`_UnknownFormatOdds`, and the docs define `MyStats`, `MyOdds`, `LiveStats` and `LiveOdds`. The `name` attributes are
`sample_soccer`, `football_data`, `nba`, `euroleague` and `odds_api`, but `mcp/_builders.py` keys `STATS_SOURCES` and
`ODDS_SOURCES` by `football-data`, `euroleague`, `nba` and `odds-api`. `CHANGELOG.md` is generated from the commits and
is not edited.

## Goals / Non-Goals

**Goals:**

- One naming pattern for every source class, `<Vendor><Kind>Source`, the test and example ones included.
- One name per source, its `name` attribute, used by the MCP server as well.
- No mention of an old name left in the code, docs, specs or constitution.

**Non-Goals:**

- Aliases or deprecation warnings for the old names. The release is already breaking, and an alias would be a second
  name to document.
- Renaming the module files.
- Renaming the shared parts `SampleSource`, `FootballDataSource` and the test `_Feed`, which two sources share and are
  not sources themselves.

## Decisions

- **Mechanical rename by whole word.** Each old name is replaced as a whole word, so `FootballDataStats` does not match
  inside `FootballDataStatsSource` on a second pass. The renames are checked with a search for each old name
  afterwards.
- **`OddsApi` becomes `OddsApiOddsSource`**, keeping the vendor's name whole and adding the kind like the others, even
  though it repeats "Odds".
- **A test double is named for what it is plus its kind**: `_FrameStatsSource`, `_FrameOddsSource`,
  `_FeedStatsSource`, `_StatsSource`, `_OddsSource`, `_ItemsOnlyStatsSource`, `_AmericanOddsSource`,
  `_RecordingOddsSource` and `_UnknownFormatOddsSource`. The documented `MyStats`, `MyOdds`, `LiveStats` and `LiveOdds`
  become `MyStatsSource`, `MyOddsSource`, `LiveStatsSource` and `LiveOddsSource`.
- **`name` stays an explicit `ClassVar`.** A shared part such as `SampleSource` gives one `name` to two classes, so
  deriving it from the class name would need the shared part to know its subclasses. The rule is checked by a test
  instead: each shipped source's `name` equals its class name, `StatsSource` or `OddsSource` removed, in snake case.
  Only `euroleague` changes, to `euro_league`.
- **The MCP registries are keyed by `name`**, built as `{cls.name: cls for cls in (...)}`, so the two cannot drift.
  `KEYED_SOURCES` becomes `{OddsApiOddsSource.name}`.
- **Main specs and the constitution are renamed in place.** Their mentions are examples and scenarios. The delta
  carries the naming requirement and the two MCP requirements whose text names the sources. The archived changes keep
  the names they were written with.
- **The constitution gains a rule in Naming**, a source class named `<Vendor><Kind>Source` with its `name` the vendor
  part in snake case, with an example and a counter-example, as a MINOR amendment to 16.1.0 with a Sync Impact Report
  entry. Its examples use the new names.

## Risks / Trade-offs

- **[Old pickles and MCP clients]** A dataloader saved with an old class cannot be loaded, and an MCP client passing
  `football-data` is refused. → Noted in the proposal. The refusal lists the names it accepts.
- **[A missed mention]** A doc or example may keep an old name. → The strict docs build runs the examples, and a search
  for each old name over the repository, the archive excepted, must come back empty.
