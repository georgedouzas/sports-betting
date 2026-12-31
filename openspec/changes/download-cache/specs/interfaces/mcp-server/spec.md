## ADDED Requirements

### Requirement: Cache arguments

`available_params`, `odds_types`, `extract_train_data`, `extract_exploration_data` and `build_dataloader` SHALL take
`cache_dir`, a directory or `None` by default, and `cache_max_age`, seconds or `None`. With a `cache_dir`, the
dataloader's statistics and odds sources SHALL share one `DownloadCache` of the two. Without one, no source SHALL cache.

#### Scenario: Both sources share the cache

- **WHEN** the user calls `build_dataloader(stats='football_data', odds='football_data', cache_dir='/tmp/sb',
  cache_max_age=3600)`
- **THEN** the dataloader's `stats.cache` and `odds.cache` both equal `DownloadCache('/tmp/sb', max_age=3600)`

#### Scenario: No cache by default

- **WHEN** the user calls `build_dataloader(stats='football_data')`
- **THEN** the dataloader's `stats.cache` is `None`
