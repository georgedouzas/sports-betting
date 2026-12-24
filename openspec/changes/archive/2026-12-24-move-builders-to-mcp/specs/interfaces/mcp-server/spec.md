# Delta for interfaces/mcp-server

## ADDED Requirements

### Requirement: Build a dataloader from source names
`sportsbet.mcp.build_dataloader(stats, odds=None, leagues=None, divisions=None, years=None, odds_key_env='ODDS_API_KEY',
odds_markets=None, odds_regions=None, odds_moments=None, aliases=None)` SHALL return a `DataLoader`. `stats` SHALL be
one of `football-data`, `euroleague` and `nba`. `odds` SHALL be `None`, `football-data` or `odds-api`. The non-empty
lists among `leagues`, `divisions` and `years` SHALL form the `param_grid`.

#### Scenario: Sources by name
- **WHEN** the user calls `build_dataloader(stats='football-data', odds='football-data', leagues=['England'],
  divisions=[1], years=[2025])`
- **THEN** the dataloader's `stats` is a `FootballDataStats` and its `odds` is a `FootballDataOdds`

### Requirement: Build errors
`build_dataloader` SHALL raise `BuildError`, a subclass of `ValueError`, when `stats` or `odds` names no known source,
when `odds='odds-api'` and the environment variable named by `odds_key_env` is empty, when an `odds_moments` entry is
not `status:minutes` with a known status, or when an `aliases` entry is not two non-empty names joined by `=`.

#### Scenario: An unknown statistics source
- **WHEN** the user calls `build_dataloader(stats='unknown')`
- **THEN** a `BuildError` is raised whose message contains `is not a statistics source`

#### Scenario: A keyed odds source without its key
- **GIVEN** the variable `ODDS_API_KEY` is unset
- **WHEN** the user calls `build_dataloader(stats='football-data', odds='odds-api')`
- **THEN** a `BuildError` is raised whose message names `ODDS_API_KEY`

### Requirement: Build extraction settings from text
`sportsbet.mcp.build_extraction_settings(odds_type=None, drop_na_thres=None, target_event_status=None, target_event_time=None,
input_event_status=None, input_event_time=None)` SHALL return the keyword arguments for `extract_train_data`. It SHALL
convert the two times from text such as `45min` to `pd.Timedelta`, and it SHALL drop every argument that is `None`.

#### Scenario: Text times become Timedeltas
- **WHEN** the user calls `build_extraction_settings(odds_type='market_average', target_event_time='45min')`
- **THEN** it returns `{'odds_type': 'market_average', 'target_event_time': pd.Timedelta('45min')}`

### Requirement: Build a bettor from text
`sportsbet.mcp.build_bettor(model)` SHALL return a bettor from a Python expression, evaluated with every scikit-learn estimator,
`make_pipeline`, `make_column_transformer`, `ClassifierBettor`, `OddsComparisonBettor` and `BettorGridSearchCV` in
scope. A `model` with a colon and no parenthesis SHALL be read as `path.py:name`, the object `name` in that file. It
SHALL raise `BuildError` when the text is not a model, the reference is not loadable, or the result is not a bettor.

#### Scenario: A bettor from a file
- **GIVEN** a file `bettors.py` that defines `bettor = OddsComparisonBettor()`
- **WHEN** the user calls `build_bettor(f'{path}:bettor')`
- **THEN** it returns `OddsComparisonBettor()`

#### Scenario: An expression that is not a model
- **WHEN** the user calls `build_bettor('NotAModel(')`
- **THEN** a `BuildError` is raised whose message contains `is not a model`

#### Scenario: An estimator that is not a bettor
- **WHEN** the user calls `build_bettor('LogisticRegression()')`
- **THEN** a `BuildError` is raised whose message contains `is not a bettor`

### Requirement: Staking strategies are in a model's scope
`build_bettor` SHALL evaluate a model expression with `FixedStaking`, `ProportionalStaking` and `KellyStaking` in scope,
beside the estimators and bettors it already offers, so a model written as text can carry a staking strategy.

#### Scenario: A bettor with a staking strategy
- **WHEN** the user calls `build_bettor('OddsComparisonBettor(stake=KellyStaking(fraction=0.5))')`
- **THEN** it returns an `OddsComparisonBettor` whose `stake` is `KellyStaking(fraction=0.5)`
