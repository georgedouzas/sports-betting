# Delta for dataloaders/data-extraction

## MODIFIED Requirements

### Requirement: DataLoader takes its sources explicitly
`DataLoader(param_grid=None, stats=None, odds=None, aliases=None, odds_type=None, target_event_status=None,
target_event_time=None, input_event_status=None, input_event_time=None)` SHALL read statistics from `stats` and odds from `odds`. Without a
`stats` source an extraction SHALL raise `ValueError` containing `does not choose where its data comes from`. The
`odds` source is optional, and a dataloader without odds SHALL carry no markets.

#### Scenario: No statistics source
- **WHEN** the user calls `DataLoader().extract_train_data()`
- **THEN** a `ValueError` is raised whose message contains `does not choose where its data comes from`

### Requirement: The sport belongs to the sources
An extraction SHALL set `sport_` to the sport of the statistics source. An odds source whose sport is `None` SHALL
pair with a statistics source of any sport. Statistics and odds sources of different sports SHALL make an extraction
raise `ValueError`, with a message containing `about different sports`.

#### Scenario: The sport comes from the statistics source
- **WHEN** the user extracts exploration data from `DataLoader(stats=SampleSoccerStats(), odds=SampleSoccerOdds())`
- **THEN** its `sport_` is `'soccer'`

#### Scenario: A multi-sport odds vendor takes the paired sport
- **WHEN** the user extracts data from a dataloader over basketball statistics and `OddsApi(key_env='ODDS_API_KEY')`
- **THEN** its `sport_` is `'basketball'`

#### Scenario: Different sports are refused
- **WHEN** the user calls `DataLoader(stats=NBAStats(), odds=FootballDataOdds()).extract_exploration_data()`
- **THEN** a `ValueError` is raised whose message contains `about different sports`

### Requirement: Training data shape
`extract_train_data()` SHALL take no argument and use the dataloader's `odds_type` and moments. It SHALL return `(X, Y, O)`, three pandas
DataFrames with the same rows and the same `DatetimeIndex` named `date`. Each row SHALL be one match.

#### Scenario: Aligned training data
- **WHEN** the user extracts training data with `odds_type='market_average'`
- **THEN** `X`, `Y` and `O` are DataFrames of equal length
- **AND** `X.index` is a `DatetimeIndex` equal to `Y.index` and to `O.index`

### Requirement: Target moment parameters
`target_event_status` SHALL be `None`, `'inplay'` or `'postplay'`, and `None` SHALL mean `'postplay'`. Another string
SHALL make an extraction raise `ValueError` with `Invalid target event status`, and a value that is not a string
`TypeError`. `target_event_time` SHALL be `None`, meaning zero minutes, or a `pd.Timedelta`. Another type SHALL raise
`TypeError`, and a negative time `ValueError`.

#### Scenario: An unknown target status
- **WHEN** the user calls `DataLoader(stats=SampleSoccerStats(), target_event_status='invalid').extract_exploration_data()`
- **THEN** a `ValueError` is raised whose message contains `Invalid target event status`

#### Scenario: A target status that is not a string
- **WHEN** the user extracts with `target_event_status=123`
- **THEN** a `TypeError` is raised

#### Scenario: A negative target time
- **WHEN** the user extracts with `target_event_time=pd.Timedelta('-10min')`
- **THEN** a `ValueError` is raised whose message contains `The event time`

#### Scenario: A target time that is not a Timedelta
- **WHEN** the user extracts with `target_event_time='10min'`
- **THEN** a `TypeError` is raised

### Requirement: Input horizon parameters
`input_event_status` SHALL be `None` or one of `'preplay'`, `'inplay'` and `'postplay'`. Another string SHALL make an
extraction raise `ValueError` with `Invalid input event status`, and a value that is not a string `TypeError`.
`input_event_time` SHALL be `None`, meaning zero minutes, or a non-negative `pd.Timedelta`. When set, the horizon SHALL
keep only snapshots at or before it as features.

#### Scenario: A pre-match horizon
- **WHEN** the user extracts training data with `input_event_status='preplay'` and
  `input_event_time=pd.Timedelta('0min')`
- **THEN** no column of `X` contains `__inplay__`

#### Scenario: An in-play horizon at 30 minutes
- **WHEN** the user extracts training data with `input_event_status='inplay'` and
  `input_event_time=pd.Timedelta('30min')` on data with in-play snapshots at 30, 60 and 90 minutes
- **THEN** some column of `X` contains `__inplay__30min`
- **AND** no column of `X` contains `__inplay__60min` or `__inplay__90min`

### Requirement: Resolved moment attributes
After an extraction, the dataloader SHALL expose the resolved `target_event_status_`, `target_event_time_`,
`input_event_status_` and `input_event_time_`, the sorted providers `odds_types_`, the market columns `targets_`, and the column
indexes `input_cols_`, `output_cols_` and `odds_cols_`. `output_cols_` SHALL be `None` after an exploration
extraction.

#### Scenario: Defaults are resolved
- **WHEN** the user extracts training data with `odds_type='market_average'` and no moments
- **THEN** `target_event_status_` is `'postplay'` and `target_event_time_` is `pd.Timedelta('0min')`

### Requirement: Exploration data
`extract_exploration_data()` SHALL take no argument and use the dataloader's moments. It SHALL return only the features
`X`, with no targets and no odds, and SHALL work for a dataloader without odds.

#### Scenario: Features without odds
- **GIVEN** a dataloader over two matches and no odds
- **WHEN** the user calls `extract_exploration_data()`
- **THEN** it returns a non-empty DataFrame with two rows

### Requirement: Fixtures share the training columns
`extract_fixtures_data` SHALL return `(X, None, O)`. `X` and `O` SHALL have exactly the columns of the training `X` and
`O`, in the same order, built with the dataloader's moments. A column the fixtures lack SHALL be filled with missing
values. With no fixtures, `X` and `O` SHALL be empty frames with those columns and a `date` index.

#### Scenario: Matching columns
- **WHEN** the user calls `extract_train_data()` and then `extract_fixtures_data()`
- **THEN** the fixtures `Y` is `None`
- **AND** the fixtures `X` and `O` have the columns of the training `X` and `O`

#### Scenario: A finished season has no fixtures
- **GIVEN** a dataloader over the bundled sample season, which is finished
- **WHEN** the user extracts training data with `odds_type='market_average'` and then calls `extract_fixtures_data()`
- **THEN** the fixtures `X` and `O` have zero rows and the training columns

### Requirement: Save and load a dataloader
`save_dataloader(dataloader, path)` SHALL write the dataloader, with the snapshots and settings it holds, to `path`
with cloudpickle. `load_dataloader(path)` SHALL read it back. A source API key SHALL NOT be stored in the file, since a
source names its key by environment variable.

#### Scenario: A loaded dataloader extracts fixtures with the training columns
- **GIVEN** a dataloader that extracted training data and was saved with `save_dataloader(dataloader, path)`
- **WHEN** the user calls `load_dataloader(path).extract_fixtures_data()`
- **THEN** the fixtures `X` has the columns of the training `X`

### Requirement: Event snapshots are the input format
A dataloader SHALL read two long tables, `stats` and `odds`. Each row MUST carry the identity columns `date`, `league`,
`division`, `year`, `home_team` and `away_team`, and the event columns `event_status` and `event_time`. The `odds`
table MUST also carry a `provider` column. A missing identity or event column SHALL raise `ValueError` naming the
missing columns. A missing `provider` column SHALL raise `ValueError`.

#### Scenario: Statistics without a team column are refused
- **GIVEN** statistics snapshots without the `home_team` column
- **WHEN** the user extracts training data with `odds_type='market_average'`
- **THEN** a `ValueError` is raised whose message contains `missing the required columns`

### Requirement: A feature is never later than the odds
The bet moment SHALL be the latest moment before the target at which the selected odds are quoted. When no input
horizon is set, features and odds SHALL be capped at the bet moment. When an input horizon later than the bet moment is
set, extraction SHALL raise `ValueError` with a message containing `could not have had`. Exploration and odds-free
extractions have no bet moment.

#### Scenario: Pre-match odds keep in-play features out
- **GIVEN** statistics with an in-play snapshot at 45 minutes and odds quoted only before kick-off
- **WHEN** the user extracts training data with `odds_type='book'`
- **THEN** no column of `X` contains `inplay`

#### Scenario: In-play odds allow in-play features
- **GIVEN** the same statistics and odds quoted before kick-off and at 45 minutes in play
- **WHEN** the user extracts training data with `odds_type='book'`
- **THEN** some column of `X` contains `inplay`

#### Scenario: A horizon later than the odds is refused
- **GIVEN** odds quoted only before kick-off
- **WHEN** the user extracts training data with `odds_type='book', input_event_status='inplay',
  input_event_time=pd.Timedelta('45min')`
- **THEN** a `ValueError` is raised whose message contains `could not have had`

### Requirement: Every match with a target is kept
A match that has a snapshot at the target moment SHALL be a row of `X`, even when it has no feature values. A match
whose target outcomes are missing SHALL be dropped from `X`, `Y` and `O` together.

#### Scenario: A match with no features survives
- **GIVEN** two matches, the first with no pre-match feature value
- **WHEN** the user extracts training data with `odds_type='book'`
- **THEN** `X`, `Y` and `O` each have two rows

### Requirement: Target column naming
`Y` SHALL hold one column per market, named `{market}__{target_event_status}__{n}min`. A market of the market model
SHALL take the value it settles to, as "Known markets are settled" says. Any other market SHALL take the value of the
statistics column of the same name at the target moment.

#### Scenario: Default postplay targets
- **WHEN** the user calls `extract_train_data()` on data whose markets are `home_goals` and `away_goals`
- **THEN** the columns of `Y` are `['home_goals__postplay__0min', 'away_goals__postplay__0min']`

#### Scenario: In-play targets
- **WHEN** the user extracts training data with `odds_type='market_average'`, `target_event_status='inplay'` and
  `target_event_time=pd.Timedelta('60min')`
- **THEN** `Y` contains `moneyline_home_regulation__inplay__60min`

### Requirement: Odds column naming and provider selection
`O` SHALL hold the odds of the provider named by `odds_type`, with columns named
`{provider}__{market}__{event_status}__{n}min`. `odds_type=None` SHALL give an `O` with no columns. An `odds_type`
that is not among the providers SHALL make an extraction raise `ValueError` with `Invalid odds type`, listing the
providers.

#### Scenario: One provider is selected
- **WHEN** the user extracts training data with `odds_type='market_maximum'`
- **THEN** every column of `O` starts with `market_maximum__`

#### Scenario: No odds type
- **WHEN** the user extracts training data with `odds_type=None`
- **THEN** `O` has zero columns

#### Scenario: An unknown odds type
- **WHEN** the user extracts training data with `odds_type='bet365'` on data whose providers are `market_average` and
  `market_maximum`
- **THEN** a `ValueError` is raised whose message contains `Invalid odds type`

### Requirement: Fixtures are future matches without a target snapshot
`extract_fixtures_data` SHALL keep only matches whose `date` is at or after the current UTC time. It SHALL exclude
every match that already has a snapshot at the stored target moment. Its odds SHALL be those of the
dataloader's `odds_type`, and `None` SHALL give no odds.

#### Scenario: The upcoming match is returned
- **GIVEN** snapshots with played matches and one upcoming match between Arsenal and Chelsea
- **WHEN** the user extracts training data with `odds_type='market_average'` and then calls `extract_fixtures_data()`
- **THEN** the fixtures `X` has the single row with `home_team` `Arsenal` and `away_team` `Chelsea`

### Requirement: Layout is derived from the data
The dataloader SHALL derive the layout from the snapshots. The odds providers SHALL come from the `provider` column.
The markets SHALL be the odds value columns. The features SHALL be the statistics value columns. A statistics column
whose non-null values are constant within every match SHALL be fixed. Any other statistics column, and every odds
column, SHALL be time varying.

#### Scenario: Providers and markets come from the odds
- **GIVEN** a source whose odds carry one provider `acme` and one value column `moneyline_home_regulation`
- **WHEN** the user extracts training data with `odds_type='acme'`
- **THEN** `odds_types_` is `['acme']`
- **AND** `Y` has the single column `moneyline_home_regulation__postplay__0min`
- **AND** `O` has the single column `acme__moneyline_home_regulation__preplay__0min`

## ADDED Requirements

### Requirement: Every extraction downloads
Each call to `extract_train_data`, `extract_exploration_data` or `extract_fixtures_data` SHALL download the data it
needs, as `fit` fits again, and hold the snapshots it read as `stats_` and `odds_`. No extraction SHALL reuse the
snapshots of an earlier one.

#### Scenario: A changed selection is downloaded
- **GIVEN** a dataloader that extracted exploration data for the England 2024 season
- **WHEN** the user sets `param_grid` to the Spain 2024 season and extracts again
- **THEN** the Spain 2024 item is fetched and `param_grid_` names Spain alone

## REMOVED Requirements

### Requirement: Dropping sparse feature columns
**Reason**: Choosing columns by their missing values is a modelling step, and it made the fixtures' columns depend on
how sparse the training data was.
**Migration**: Drop the columns in the model pipeline, for example with a column selector, or rely on `SimpleImputer`,
which drops the columns that are all missing.

### Requirement: A dataloader of your own
**Reason**: Where the data comes from is a source's job, so the dataloader has one implementation and no base class.
**Migration**: Write a `BaseStatsSource` and a `BaseOddsSource` whose `get_data` returns your snapshots, reading local
files through `download` with `file://` URLs, and pass them to `DataLoader`.

### Requirement: Extraction reuses the snapshots it holds
**Reason**: A cache keyed on `odds_type` alone silently ignored a changed `param_grid`, source or moment.
**Migration**: Keep the returned `X`, `Y` and `O`, or save them, instead of extracting again.

### Requirement: Available odds types
**Reason**: It downloaded the statistics and the odds to list the providers and then threw them away.
**Migration**: Read `odds_types_` after an extraction, or read the providers in the error a wrong `odds_type` raises.

### Requirement: A bare call repeats the last extraction
**Reason**: Every setting is a constructor argument, so every call is a bare call, and each downloads.
**Migration**: Keep the returned data, or save it, to use it again without downloading.
