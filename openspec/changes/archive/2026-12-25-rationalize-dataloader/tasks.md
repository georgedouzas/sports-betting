# Tasks

## 1. Dataloader

- [x] 1.1 Merge `dataloaders/_base.py` and `_sourced.py` into `_dataloader.py`, with one `DataLoader` and every helper
  a private method, named and merged as the design's table says. Remove the hooks, `sources_` and `get_odds_types`.
  Merge the two test modules into `test_dataloader.py`, over a test source instead of a subclass. Test "DataLoader
  takes its sources explicitly" and "Layout is derived from the data".
- [x] 1.2 Move `odds_type` and the four moments to the constructor and check them on extraction, setting
  `odds_types_`. Test "Training data shape", "Target moment parameters", "Input horizon parameters", "Resolved moment
  attributes", "Odds column naming and provider selection", "Exploration data" and the fixtures scenarios.
- [x] 1.3 Remove the held-snapshot cache, so every extraction downloads. Test "Every extraction downloads".
- [x] 1.4 Remove `drop_na_thres` and `drop_na_thres_`, and check that `X` keeps every pivoted feature.
- [x] 1.5 Set `sport_` on extraction, with the same-sport check there. Test "The sport belongs to the sources".
- [x] 1.6 Normalize each snapshot once.
- [x] 1.7 Replace `save` with `save_dataloader`, exported from `sportsbet.dataloaders`. Test "Save and load a
  dataloader".

## 2. Callers

- [x] 2.1 Give `build_dataloader` `odds_type` and the four moments, the times as text, remove
  `build_extraction_settings` and `drop_na_thres` from the MCP tools, read `odds_types_` in the `odds_types` tool, and
  test the MCP scenarios.
- [x] 2.2 Update the dataloader guide, the README and the examples to the constructor form and `save_dataloader`.

## 3. Verification

- [x] 3.1 Run the full gate: formatting, `pdm run checks`, the strict docs build and `pdm run tests`.

## Workflow follow-up

- The evaluation classes are left to a later change.
