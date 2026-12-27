# Tasks

## 1. Source contract

- [x] 1.1 Add `required_params: ClassVar[list[str]] = []` to `BaseSource` and check it in `get_items` after `check_param_grid`, raising `ValueError` naming the source and the missing keys, also for no grid
- [x] 1.2 Add `BaseSource.get_all_params()`, the distinct `params` of `get_items()` in the source's order, with a doctest
- [x] 1.3 Test in `tests/sources/test_base.py`: listing, duplicates listed once, a required key left out, no grid with required keys, a key outside the required ones still allowing every value

## 2. OddsApi

- [x] 2.1 Set `required_params` to the six grid keys; remove `_check_seasons` and the `None` check in `_get_items`
- [x] 2.2 Make `_list_moments` read the moments without the closing default, keeping the check of the priceable moments
- [x] 2.3 Override `get_all_params()` with the mapped leagues × years from `HISTORICAL_START.year` to the year after now, without a request
- [x] 2.4 Update the docstrings and the doctest: the required keys, the listing, and the closing price named explicitly
- [x] 2.5 Update `tests/sources/odds/test_odds_api.py`: remove the closing-default and live-only tests, add no-dates raising, required moments, and the listing without a request

## 3. Dataloader and MCP

- [x] 3.1 In `DataLoader._build_odds_grid`, skip a season without matches and give a season with no priced moment the closing moment
- [x] 3.2 Test in `tests/dataloaders/test_dataloader.py` that statistics of results alone are priced at `preplay` 0
- [x] 3.3 Make the MCP `_read_available_params` return `stats_source.get_all_params()`

## 4. Docs and gate

- [x] 4.1 Document `get_all_params()` and `required_params` in `docs/overview/user_guide/sources.md`, update the `OddsApi` grid example, and use `get_all_params()` in the "Available parameters" section of `docs/overview/user_guide/dataloader.md`
- [x] 4.2 Update `docs/examples/sources/plot_odds_api.py` and `plot_custom_source.py` if they rely on the removed defaults
- [x] 4.3 Run the gate: formatting twice, checks, docs build, tests
