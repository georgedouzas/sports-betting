# Tasks

## 1. Modules

- [x] 1.1 Replace `RawItem`, `RawPayload` and `fetch_payloads` in `sources/_fetcher.py` with `Item(url, params)` and the
  public `download(urls)`, which reads a repeated URL once and names a failed URL without its query. Test "Downloading"
  and "HTTP errors raise", and that `from sportsbet.sources import RawItem` raises `ImportError`.
- [x] 1.2 Move the schemas, `required_col` and `optional_col` into `dataloaders/_schemas.py` and export them from
  `sportsbet.dataloaders` only. Move their tests to `tests/dataloaders/test_schemas.py` and check that they pass.
- [x] 1.3 Make `read_csv_content` the football-data feed's private `_read_csv`, and move `ROLLING_GAMES` to the feeds
  whose form features use it.

## 2. Source bases

- [x] 2.1 Reduce the bases to `get_items` and `get_data`, the odds `get_items` taking `schedule=None`. Drop `kind`, make
  `needs_schedule` a boolean class attribute, and remove every other source method. Test "Abstract source contract",
  "Source identity" and "Statistics and odds sources are distinguishable".
- [x] 2.2 Make `FootballDataSource` and `SampleSource` plain classes. Give football-data an item per season file, and
  its fixtures file as an item of each league's latest season, with no state kept between calls. Test the football-data
  and sample scenarios.
- [x] 2.3 Rewrite the NBA, EuroLeague and Odds API sources to the two methods. The Odds API's items carry the moment
  they price, and its key is added in `get_data`. Rename `_read_now` and `_read_main_line` to `_get_now` and
  `_find_main_line`. Test their scenarios, answering their downloads from recorded bytes.

## 3. Callers

- [x] 3.1 Make the dataloader select the items of the chosen seasons, or of each league's season in progress for the
  fixtures, build the schedule for an odds source that needs one, and convert prices from `odds_format`. Test "Odds
  format" through the dataloader, and check that the dataloader tests pass.
- [x] 3.2 Make the reconciliation helpers private and test them through `resolve_odds`, covering the scenarios of
  "Team names matched by spelling".
- [x] 3.3 Update the MCP server, the docs, the examples and the README to the new methods and imports.

## 4. Verification

- [x] 4.1 Run the full gate: formatting, `pdm run checks`, the strict docs build and `pdm run tests`.

## Workflow follow-up

- The dataloader and evaluation classes are left to a later change.
