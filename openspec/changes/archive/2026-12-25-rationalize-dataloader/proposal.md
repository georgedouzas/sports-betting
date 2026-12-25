## Why

The dataloader is split over an abstract base and its one implementation, joined by three private hooks. Since a
source is now its items and a way to get their data, and `download` reads `file://`, the base no longer has a second
use: data of your own goes in a source. The extraction methods repeat the same four moment arguments, while the
fixtures silently reuse the ones of training. The dataloader also filters feature columns by missingness, which is a
modelling step, and some names do not say what they are: `sport_` is read off the source rather than learned, and
`sources_` returns the arguments it was given.

## What Changes

- **BREAKING** `BaseDataLoader` is removed, with its hooks `_load_snapshots`, `_load_fixtures_snapshots` and
  `_list_all_params`. `DataLoader` is the one dataloader, and data of your own comes in through a source.
- **BREAKING** `target_event_status`, `target_event_time`, `input_event_status` and `input_event_time` move from the
  extraction methods to the `DataLoader` constructor, so training, exploration and fixtures share one moment.
- **BREAKING** `drop_na_thres` and `drop_na_thres_` are removed. Dropping sparse columns belongs in the model pipeline.
- **BREAKING** `sport_` is learned by an extraction instead of read on access, and the same-sport check runs there.
  `sources_` is removed, since `stats` and `odds` are the sources.
- **BREAKING** `DataLoader.save(path)` becomes `save_dataloader(dataloader, path)`, a pair with `load_dataloader`, as
  the bettors have `save_bettor` and `load_bettor`.
- Every snapshot is normalized once.
- **BREAKING** `sportsbet.mcp.build_extraction_settings` is removed. `build_dataloader` takes the moments as text, and the
  MCP tools no longer take `drop_na_thres`.

## Capabilities

### New Capabilities

None.

### Modified Capabilities

- `dataloaders/data-extraction`: one dataloader with the moments in its constructor, no column dropping, `sport_`
  learned, a save function, and the base class removed.
- `interfaces/mcp-server`: the moments reach the dataloader through `build_dataloader`, and `drop_na_thres` and
  `build_extraction_settings` go.

## Impact

- Code: `dataloaders/_base.py` and `dataloaders/_sourced.py` merge, `dataloaders/__init__.py`, `mcp/_builders.py` and
  `mcp/_server.py`.
- Tests: the dataloader tests build a `DataLoader` over the sample or a test source instead of subclassing the base,
  and the MCP tests drop `drop_na_thres`.
- Docs: the dataloader guide and the dataloader and modelling examples.
- Users who subclass `BaseDataLoader`, pass moments or `drop_na_thres` to an extraction, read `sources_`, or call
  `save` must update.
