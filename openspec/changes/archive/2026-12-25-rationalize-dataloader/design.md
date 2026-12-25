# Design

## Context

`BaseDataLoader` holds the extraction, and `DataLoader` fills its three private hooks with the sources. The base was
there for data that is already on a machine, which a source now covers. The four moment arguments are repeated on two
extraction methods and stored for the fixtures, which take none.

## Goals / Non-Goals

**Goals:**

- One dataloader, configured in its constructor in the scikit-learn way, with the learned state in `..._` attributes.
- One moment for training, exploration and fixtures.
- No modelling decision in the dataloader.

**Non-Goals:**

- Changing the shape of `X`, `Y` and `O`, or how they are pivoted.
- The evaluation classes, left to a later change.

## Decisions

### One concrete class

```
DataLoader(param_grid=None, stats=None, odds=None, aliases=None, odds_type=None,
           target_event_status=None, target_event_time=None,
           input_event_status=None, input_event_time=None)

    extract_train_data()        -> X, Y, O
    extract_exploration_data()  -> X
    extract_fixtures_data()     -> X, None, O

save_dataloader(dataloader, path)
load_dataloader(path)
```

Where the data comes from varies, and the sources already carry that variation, so the dataloader has nothing left to
override. Like scikit-learn's `Pipeline`, it is a concrete class you plug parts into. The constructor arguments keep
their current order, with `odds_type` and the moments appended, so existing positional calls still work.

### The settings in the constructor

`odds_type` and the moments are settings of the dataloader, as hyperparameters are of an estimator. An extraction
checks them and stores the resolved `target_event_status_` and the rest. The fixtures then cannot be built at a moment,
or with a provider, the training was not, and the three extract methods take no argument.

### Every extraction downloads

An extraction downloads what it needs, as `fit` fits again. The cache it replaces was keyed on `odds_type` alone, so a
changed `param_grid` was silently ignored. Reloading a dataloader still serves the fixtures, which always downloaded.

### Providers are learned

`get_odds_types` goes. It downloaded both sources to list the providers, since an odds source priced by kick-off needs
the statistics for its schedule. An extraction sets `odds_types_` instead, and a wrong `odds_type` raises an error
listing them.

### Learned attributes end in an underscore

`sport_` is set by an extraction, which also checks that the two sources are about the same sport, as `fit` checks
its parameters. `sources_` goes, since `stats` and `odds` are the sources.

### No column dropping

`drop_na_thres` removed columns by their missing values, a modelling step that made the fixtures' columns depend on
the training data. The columns of `X` are now the pivoted features. `SimpleImputer` already drops the columns that are
all missing.

### Save and load as functions

`save_dataloader` and `load_dataloader` pair as `save_bettor` and `load_bettor` do.

### One self-contained class

`dataloaders/_base.py` and `dataloaders/_sourced.py` merge into `dataloaders/_dataloader.py`. Every helper becomes a
private method of `DataLoader`, static where it reads no state, and the moments are read from `self` instead of being
passed down. Only `save_dataloader`, `load_dataloader` and the constants stay at module level.

| Area | Method | Replaces |
| --- | --- | --- |
| Settings | `_check_sources` | `_resolve_sources`, and sets `sport_` |
| | `_check_moments` | `_resolve_params` |
| Seasons | `_get_season` | `_identify_season` |
| | `_select_seasons(stats_items, odds_items)` | `_list_seasons`, `_get_catalogue`, `_list_all_params`, `_filter_params` |
| | `_select_latest_seasons` | `_select_current_seasons` |
| | `_select_items` | `_select_items` |
| Download | `_download(upcoming)` | `_load_seasons`, `_load_snapshots`, `_load_fixtures_snapshots`, the loading half of `_load` |
| | `_convert_prices` | `_convert_prices` |
| | `_normalize_dtypes` | `_normalize_snapshot_dtypes`, called once per frame |
| | `_build_empty_odds`, `_is_upcoming` | unchanged |
| Schemas | `_derive_metadata(data, cols, fixed)` | `_derive_metadata`, `_mark_fixed_cols` |
| | `_build_schema(base, metadata)` | `_build_stats_schema`, `_build_odds_schema`, `_build_value_namespace`, `_to_field_name` |
| | `_validate(stats, odds)` | `_validate_snapshots`, the schema half of `_load`, the checks of `_extract_inputs` |
| Shaping | `_build_column_name` | `_build_moment_column`, `_build_odds_column` |
| | `_mask_moments` | `_build_feature_mask` |
| | `_find_bet_moment`, `_list_identity_cols`, `_pivot_features`, `_pivot_odds`, `_pivot_lines` | unchanged, reading the moments from `self` |
| | `_find_latest_lines` | `_read_latest_lines`, since `read_` turns bytes into records |
| | `_build_inputs` | `_extract`, the shaping half of `_extract_inputs` |
| | `_settle_markets` | `_settle_targets` |
| | `_build_targets` | `_extract_targets` |
| Removed | | `_apply_drop_na`, `sources_`, `get_odds_types`, `save` |

The tests `tests/dataloaders/test_base.py` and `test_sourced.py` merge into `test_dataloader.py`, matching the module.

## Risks / Trade-offs

- [Breaking] Every extraction call with moments or `drop_na_thres`, and every subclass of `BaseDataLoader`, must be
  rewritten. → The guide and the examples show the constructor form and a source of your own.
- [Lost convenience] A model that relied on the dropped columns now sees all of them. → The guide shows the
  pipeline step that drops them.
