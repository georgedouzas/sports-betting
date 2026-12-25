## Why

The classes have grown by accretion, and the sources show it most. Whether a source is a statistics or an odds source
is said twice, by its base class and by a `kind` attribute. A source is spread over four to seven methods that pass
items and payloads between them, a catalogue step, a required step, a fixtures step and a read step, and one of them
quietly depends on another having run first. Code is shared in three different ways. And the sources package exports
pieces only another package uses. This change makes a source what it is, the items it holds and a way to get their
data, and gives each class one job and one place.

## What Changes

- **BREAKING** A source has two abstract methods. `get_items()` returns every `Item` it holds, and `get_data(items)`
  returns the long snapshots of some of them. An odds source's `get_items` takes a `schedule=None`, for a vendor priced
  by kick-off. `list_available_params`, `list_index_items`, `read_catalogue`, `list_required_items`,
  `list_fixtures_items`, `request_url` and `to_snapshots` are removed.
- **BREAKING** `Item(url, params)` replaces `RawItem` and `RawPayload`. Its `params` name the season it belongs to, so the
  catalogue is the `params` of the items, and a caller selects a season by its items. The public `download(urls)` reads
  their bytes, from disk or over the network, and keeps a key in a query out of any error. `fetch_payloads` is removed.
- **BREAKING** Drop the `kind` class attribute. A source is a statistics or an odds source by its base class alone.
- **BREAKING** `needs_schedule` becomes a boolean class attribute instead of a method.
- **BREAKING** `BaseOddsSource.convert_prices` is removed. The dataloader converts prices from `odds_format`.
- The dataloader picks the items of the selected seasons, or of each selected league's season in progress for the
  fixtures, gets their data, and splits the upcoming matches by date. Football-data's fixtures file is an item of each
  league's latest season. Football-data no longer stores its catalogue on the object between calls.
- Code shared by the statistics and odds sources of one feed, football-data and the sample, lives in a plain class that
  is not itself a source.
- **BREAKING** The snapshot schemas move to the dataloaders, their one consumer: `BaseStatsSchema`, `BaseOddsSchema`,
  `required_col` and `optional_col` are imported from `sportsbet.dataloaders`.
- **BREAKING** `read_csv_content` and the reconciliation helpers `normalize_team_name`, `count_common_prefix`,
  `measure_names_similarity`, `pair_rosters`, `build_roster` and `normalize_identity` become private. `resolve_odds`
  stays public and carries their behaviour.
- The dataloader and evaluation classes are left to a later change.

## Capabilities

### New Capabilities

- `dataloaders/snapshot-schemas`: the snapshot schemas, their column definitions and their validation, moved from the
  source contract.

### Modified Capabilities

- `sources/source-contract`: a source as its items and a way to get their data, `Item` and `download`, identity without
  `kind`, `needs_schedule` as an attribute, and the catalogue, item, payload, schema and CSV requirements removed.
- `sources/football-data`: its items, with the fixtures file as an item of the latest season.
- `sources/sample`: its bundled items.
- `sources/nba`: its items, one per month of each season.
- `sources/euroleague`: its items, one per season.
- `sources/odds-api`: its items for a schedule, carrying the moment they price, and the key added inside `get_data`.
- `sources/team-reconciliation`: the six helper requirements fold into the behaviour of `resolve_odds`.

## Impact

- Code: every module of `sources`, `dataloaders/_base.py`, `dataloaders/_sourced.py`, `dataloaders/__init__.py` and
  `mcp/_server.py`.
- Tests: the source tests answer a source's downloads from recorded bytes, the schema tests move with the schemas, the
  resolver tests go through `resolve_odds`, and the price conversion is tested through the dataloader.
- Docs: the sources and dataloader guides, and the source examples.
- Users who write a source, read `kind`, call `needs_schedule()`, `convert_prices` or `list_available_params`, or
  import `RawItem`, `RawPayload`, the schemas or the helpers from `sportsbet.sources` must update.
- Getting football-data's items reads all its index pages and whole-history files, as the catalogue did without a
  selection.
