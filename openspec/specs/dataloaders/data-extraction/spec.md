# dataloaders/data-extraction Specification

## Purpose

A dataloader reads long event snapshots of statistics and odds from its sources and turns them into moment-aware
modelling data: features `X`, targets `Y` and odds `O` for training, and the same columns for upcoming fixtures.

## Requirements

### Requirement: Event snapshots are the input format
A dataloader SHALL read two long tables, `stats` and `odds`. Each row MUST carry the identity columns `date`, `league`,
`division`, `year`, `home_team` and `away_team`, and the event columns `event_status` and `event_time`. The `odds`
table MUST also carry a `provider` column. A missing identity or event column SHALL raise `ValueError` naming the
missing columns. A missing `provider` column SHALL raise `ValueError`.

#### Scenario: Statistics without a team column are refused
- **GIVEN** statistics snapshots without the `home_team` column
- **WHEN** the user extracts training data with `odds_type='market_average'`
- **THEN** a `ValueError` is raised whose message contains `missing the required columns`

### Requirement: Event statuses and event times
The `event_status` of a snapshot SHALL be one of `preplay`, `inplay` and `postplay`, ranked in that order. The
`event_time` SHALL be a time since kick-off. A numeric `event_time` SHALL be read as minutes. The `date` SHALL be
converted to a UTC timestamp. Together, `date` plus `event_time` SHALL name the instant of the snapshot.

#### Scenario: Numeric event times are minutes
- **GIVEN** snapshots whose `event_time` is the integer `0`
- **WHEN** the dataloader extracts the data
- **THEN** the event time is read as `pd.Timedelta('0min')`

### Requirement: Layout is derived from the data
The dataloader SHALL derive the layout from the snapshots. The odds providers SHALL come from the `provider` column.
The markets SHALL be the odds value columns. The features SHALL be the statistics value columns. A statistics column
whose non-null values are constant within every match SHALL be fixed, and SHALL take for each match the value of the
first moment that carries it. Any other statistics column, and every odds column, SHALL be time varying.

#### Scenario: Providers and markets come from the odds
- **GIVEN** a source whose odds carry one provider `acme` and one value column `moneyline_home_regulation`
- **WHEN** the user extracts training data with `odds_type='acme'`
- **THEN** `odds_types_` is `['acme']`
- **AND** `Y` has the single column `moneyline_home_regulation__postplay__0min`
- **AND** `O` has the single column `acme__moneyline_home_regulation__preplay__0min`

#### Scenario: A fixed feature of a match without an in-play row
- **GIVEN** statistics whose `home_form` is 1.5 on every row of two matches, and only the first match has an in-play
  row
- **WHEN** the user calls `extract_train_data()`
- **THEN** `X` has the single feature column `home_form`, and it is 1.5 for both matches

### Requirement: Snapshots are validated against derived schemas
The dataloader SHALL build pandera schemas for `stats` and `odds` from the derived layout and validate the snapshots
against them on every extraction. A snapshot that breaks its schema, such as an unknown `event_status`, SHALL raise
`pandera.errors.SchemaError`. Statistics and odds whose snapshot columns differ SHALL raise `ValueError`. The
validated snapshots SHALL be held as `stats_` and `odds_`, and the schemas as `stats_schema_` and `odds_schema_`.

#### Scenario: An unknown event status in the statistics is refused
- **GIVEN** statistics with one snapshot whose `event_status` is `halftime`
- **WHEN** the user calls `extract_train_data()`
- **THEN** a `pandera.errors.SchemaError` is raised

#### Scenario: An unknown event status in the odds is refused
- **GIVEN** odds with one snapshot whose `event_status` is `halftime`
- **WHEN** the user calls `extract_train_data()`
- **THEN** a `pandera.errors.SchemaError` is raised

#### Scenario: Mismatched snapshot columns are refused
- **GIVEN** an odds schema with an extra snapshot column the statistics schema lacks
- **WHEN** the user calls `extract_train_data()`
- **THEN** a `ValueError` is raised whose message contains `Stats and odds snapshots columns do not match`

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
- **WHEN** the user extracts exploration data from `DataLoader(stats=SampleSoccerStatsSource(), odds=SampleSoccerOddsSource())`
- **THEN** its `sport_` is `'soccer'`

#### Scenario: A multi-sport odds vendor takes the paired sport
- **WHEN** the user extracts data from a dataloader over basketball statistics and `OddsApiOddsSource(key_env='ODDS_API_KEY')`
- **THEN** its `sport_` is `'basketball'`

#### Scenario: Different sports are refused
- **WHEN** the user calls `DataLoader(stats=NBAStatsSource(), odds=FootballDataOddsSource()).extract_exploration_data()`
- **THEN** a `ValueError` is raised whose message contains `about different sports`

### Requirement: Selection of training seasons by param_grid
`param_grid` SHALL select the training seasons in the manner of scikit-learn's `ParameterGrid`. `None` SHALL select
every combination. A dictionary with keys among `league`, `division` and `year` SHALL keep the combinations whose
values are in its lists, and a missing key SHALL allow every value. A list of dictionaries SHALL keep the union. The
candidates SHALL be the combinations both sources publish. Another key MUST raise `ValueError` on extraction.

#### Scenario: Only the selected season is downloaded for training
- **GIVEN** a statistics source publishing England 2024 and England 2026
- **AND** a dataloader with `param_grid={'league': ['England'], 'division': [1], 'year': [2024]}`
- **WHEN** the user calls `extract_exploration_data()`
- **THEN** only the England 2024 training item is fetched

#### Scenario: A key outside the season keys
- **GIVEN** a dataloader with `param_grid={'leauge': ['England']}`
- **WHEN** the user calls `extract_exploration_data()`
- **THEN** Python raises `ValueError` naming `leauge` and the keys `league`, `division` and `year`
- **AND** nothing is downloaded

### Requirement: Loaded combinations are recorded
After an extraction, `param_grid_` SHALL hold the distinct `league`, `division` and `year` combinations of the loaded
statistics, as a list of dictionaries.

#### Scenario: A reloaded dataloader keeps its combinations
- **GIVEN** a dataloader that extracted training data and was saved
- **WHEN** the user loads it with `load_dataloader`
- **THEN** its `param_grid_` equals the `param_grid_` of the saved dataloader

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
- **WHEN** the user calls `DataLoader(stats=SampleSoccerStatsSource(), target_event_status='invalid').extract_exploration_data()`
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
`input_event_status_` and `input_event_time_`, the odds type `odds_type_`, the sorted providers `odds_types_`, the
odds of every provider `odds_`, the market columns `targets_`, and the column indexes `input_cols_`, `output_cols_`
and `odds_cols_`. `output_cols_` SHALL be `None` after an exploration extraction.

#### Scenario: Defaults are resolved
- **WHEN** the user extracts training data with `odds_type='market_average'` and no moments
- **THEN** `target_event_status_` is `'postplay'` and `target_event_time_` is `pd.Timedelta('0min')`

### Requirement: Features precede the target moment
Every feature in `X` SHALL come from a snapshot strictly before the target moment. A snapshot precedes the target when
its status ranks lower, or when its status is the same and its time is earlier.

#### Scenario: An in-play target at 60 minutes
- **WHEN** the user calls `extract_train_data(target_event_status='inplay', target_event_time=pd.Timedelta('60min'))`
- **THEN** `X` contains `home_goals__inplay__30min`
- **AND** no column of `X` contains `60min` or `90min`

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

### Requirement: Feature column naming
`X` SHALL hold the identity columns `league`, `division`, `year`, `home_team` and `away_team`, and the feature columns.
A fixed feature SHALL keep its bare name. A time varying feature SHALL be named `{col}__{event_status}__{n}min`, with
the event time in whole minutes. A feature SHALL appear only for the statuses at which it carries values.

#### Scenario: Fixed and time varying feature names
- **WHEN** the user calls `extract_train_data()` on data with a fixed `home_latest_streak` and an in-play `home_goals`
- **THEN** `X` contains `league`, `home_team`, `away_team` and `home_latest_streak`
- **AND** `X` contains `home_goals__inplay__30min`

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
`O` SHALL hold the odds of the provider `odds_type_`, with columns named `{provider}__{market}__{event_status}__{n}min`.
An `odds_type` that is not among the providers SHALL make an extraction raise `ValueError` with `Invalid odds type`,
listing the providers.

#### Scenario: One provider is selected
- **WHEN** the user extracts training data with `odds_type='market_maximum'`
- **THEN** every column of `O` starts with `market_maximum__`

#### Scenario: No odds type
- **WHEN** the user extracts the England sample with `odds_type=None`
- **THEN** every column of `O` starts with `market_average__`

#### Scenario: An unknown odds type
- **WHEN** the user extracts training data with `odds_type='bet365'` on data whose providers are `market_average` and
  `market_maximum`
- **THEN** a `ValueError` is raised whose message contains `Invalid odds type`

### Requirement: Every match with a target is kept
A match that has a snapshot at the target moment SHALL be a row of `X`, even when it has no feature values. A match
whose target outcomes are missing SHALL be dropped from `X`, `Y` and `O` together.

#### Scenario: A match with no features survives
- **GIVEN** two matches, the first with no pre-match feature value
- **WHEN** the user extracts training data with `odds_type='book'`
- **THEN** `X`, `Y` and `O` each have two rows

### Requirement: Extraction errors for unusable data
Extraction SHALL raise `ValueError` with `` No `inplay` or `postplay` events were found `` when the statistics hold
only `preplay` snapshots. It SHALL raise `ValueError` with `No resolvable events were found` when no match has a
snapshot at the target moment.

#### Scenario: Only pre-match statistics
- **GIVEN** statistics with only `preplay` snapshots
- **WHEN** the user calls `extract_train_data()`
- **THEN** a `ValueError` is raised whose message contains `` No `inplay` or `postplay` events were found ``

### Requirement: Training needs markets
`extract_train_data` SHALL raise `ValueError` when the odds carry no market columns, with a message containing
`no markets to predict` that names `extract_exploration_data`.

#### Scenario: A dataloader without odds
- **GIVEN** a dataloader whose odds are empty
- **WHEN** the user calls `extract_train_data()`
- **THEN** a `ValueError` is raised whose message contains `no markets to predict`

### Requirement: Exploration data
`extract_exploration_data()` SHALL take no argument and use the dataloader's moments. It SHALL return only the features
`X`, with no targets and no odds, and SHALL work for a dataloader without odds.

#### Scenario: Features without odds
- **GIVEN** a dataloader over two matches and no odds
- **WHEN** the user calls `extract_exploration_data()`
- **THEN** it returns a non-empty DataFrame with two rows

### Requirement: Fixtures need a prior extraction
`extract_fixtures_data()` SHALL raise `NotExtractedError` when the dataloader has not yet extracted training or
exploration data. `NotExtractedError` SHALL subclass scikit-learn's `NotFittedError`, so it is also a `ValueError`.

#### Scenario: Fixtures before training
- **WHEN** the user calls `extract_fixtures_data()` on a fresh dataloader
- **THEN** a `NotExtractedError` is raised whose message contains `extract_train_data`

### Requirement: Fixtures are downloaded separately
`extract_fixtures_data` SHALL download the fixtures items of the selected leagues, which describe the current season.
It SHALL NOT download the training seasons, and it SHALL download on every call.

#### Scenario: Fixtures fetch the current data
- **GIVEN** a dataloader that called `extract_exploration_data()` for the 2024 season
- **WHEN** the user calls `extract_fixtures_data()`
- **THEN** the current fixtures item is fetched
- **AND** the 2024 training item is not fetched

### Requirement: Fixtures are future matches without a target snapshot
`extract_fixtures_data` SHALL keep only matches whose `date` is at or after the current UTC time. It SHALL exclude
every match that already has a snapshot at the stored target moment. Its odds SHALL be those of `odds_type_`, and its
features SHALL carry every provider's implied probabilities and lines.

#### Scenario: The upcoming match is returned
- **GIVEN** snapshots with played matches and one upcoming match between Arsenal and Chelsea
- **WHEN** the user extracts training data with `odds_type='market_average'` and then calls `extract_fixtures_data()`
- **THEN** the fixtures `X` has the single row with `home_team` `Arsenal` and `away_team` `Chelsea`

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

### Requirement: Known markets are settled
A market of the market model SHALL be settled from the statistics of its match. A post-play target SHALL use the
scores of the market's period, read from the post-play row, or from the in-play row at the period's end for a period
that ends earlier, such as a soccer `first_half` at 45 minutes. An in-play target SHALL use the running `home_score`
and `away_score` at the target moment, and SHALL refuse with `ValueError` a period other than `regulation` or `game`.

#### Scenario: A quarter market in play is refused
- **WHEN** the user extracts `moneyline_home_first_quarter` with `target_event_status='inplay'`
- **THEN** a `ValueError` is raised whose message names `moneyline_home_first_quarter`

#### Scenario: A first half settled from the half-time row
- **GIVEN** soccer statistics of a match 0 to 2 at the 45-minute in-play row and 1 to 3 at the post-play row
- **WHEN** the user extracts `moneyline_away_first_half` with a post-play target
- **THEN** that market is won

### Requirement: Line markets settle against the selected odds
A line market SHALL settle against the line of the selected `odds_type` at the latest odds moment the features may use.
A match without that line SHALL have a missing target for that market.

#### Scenario: A push is void
- **GIVEN** a match won 2 to 1 whose selected odds quote `total_line_regulation` 3
- **WHEN** the user extracts the training data with those odds
- **THEN** its `total_over_regulation__postplay__0min` target is 0.5

### Requirement: Lines are features
Each line column of every provider SHALL become a feature of `X`, named
`{provider}__{line column}__{event_status}__{n}min` at each odds moment the input horizon keeps, since the line is
known when the bet is placed.

#### Scenario: A totals line is a feature
- **WHEN** the user extracts the England sample with `odds_type='market_average'`
- **THEN** `X` contains `market_average__total_line_regulation__preplay__0min`, and its values are 2.5

### Requirement: Every extraction downloads
Each call to `extract_train_data`, `extract_exploration_data` or `extract_fixtures_data` SHALL download the data it
needs, as `fit` fits again, and hold the snapshots it read as `stats_` and `odds_`. No extraction SHALL reuse the
snapshots of an earlier one.

#### Scenario: A changed selection is downloaded
- **GIVEN** a dataloader that extracted exploration data for the England 2024 season
- **WHEN** the user sets `param_grid` to the Spain 2024 season and extracts again
- **THEN** the Spain 2024 item is fetched and `param_grid_` names Spain alone

### Requirement: Odds selected by the statistics

An extraction SHALL select the odds items with one grid per selected season and statistics moment. Each grid names
the season's `league`, `division` and `year`, the kick-off `date` of each match the extraction reads, and the
`event_status` and `event_time` in minutes of the moment, leaving out `postplay`. A season without matches SHALL get
no grid, and one with no priced moment SHALL be priced at `preplay` 0. For fixtures, the dates SHALL be the upcoming.

#### Scenario: Odds priced at the moments of the statistics

- **GIVEN** statistics carrying `preplay` at 0, `inplay` at 45 and `postplay` at 0 for one England 2025 match
- **WHEN** a dataloader over those statistics and `OddsApiOddsSource` extracts training data
- **THEN** the odds items are requested for that match's kick-off at `preplay` 0 and `inplay` 45 only

#### Scenario: A source holding its own items ignores the dates

- **WHEN** a dataloader over `FootballDataStatsSource` and `FootballDataOddsSource` extracts the England 2025 training data
- **THEN** the England 2025 odds item is fetched

#### Scenario: Statistics carrying results alone

- **GIVEN** statistics carrying only `postplay` at 0 for one England 2025 match
- **WHEN** a dataloader over those statistics and `OddsApiOddsSource` extracts training data
- **THEN** the odds items are requested for that match's kick-off at `preplay` 0

### Requirement: The odds type defaults to the odds source's

`odds_type=None` SHALL use the odds source's `default_odds_type`. After an extraction, `odds_type_` SHALL be the odds
type used, and `None` when there is no odds source. A default the downloaded odds do not carry SHALL raise
`ValueError` with `Invalid odds type`, naming the default and listing the providers.

#### Scenario: Statistics and odds alone extract every match

- **GIVEN** the England sample's statistics and odds sources
- **WHEN** the user extracts training data with no other argument
- **THEN** `odds_type_` is `'market_average'`
- **AND** `X`, `Y` and `O` have one row per match of the sample

#### Scenario: A default the odds lack is refused

- **GIVEN** an odds source whose `default_odds_type` is `market_average` and whose odds carry only `book`
- **WHEN** the user extracts training data with no `odds_type`
- **THEN** a `ValueError` is raised whose message contains `Invalid odds type`, `market_average` and `book`

### Requirement: Implied probabilities are features

For every provider and every odds moment the input horizon keeps, each market SHALL become a feature of `X` holding
its implied probability, as "Implied probabilities" defines it, named
`{provider}__{market}_probability__{event_status}__{n}min`. `X` SHALL NOT hold prices, which stay in `O`.

#### Scenario: Every provider's probabilities are features

- **WHEN** the user extracts the England sample with `odds_type='market_average'`
- **THEN** `X` contains `market_average__moneyline_home_regulation_probability__preplay__0min` and
  `market_maximum__moneyline_home_regulation_probability__preplay__0min`
- **AND** each provider's three moneyline probabilities sum to 1 in every row

#### Scenario: In-play odds after the bet stay out

- **GIVEN** odds quoted before kick-off by `book` and at 45 minutes in play by `other`, and `odds_type='book'`
- **WHEN** the user extracts training data
- **THEN** no column of `X` contains `inplay`

### Requirement: Targets are the markets every season prices

`targets_` SHALL hold the markets the odds of `odds_type_` price in every season those odds cover, and `Y` and `O`
SHALL carry those markets alone. A market column with no price in a season SHALL NOT become a target.

#### Scenario: Empty market columns are not targets

- **GIVEN** odds of one season with moneyline prices and total columns that are empty
- **WHEN** the user extracts training data
- **THEN** `Y` and `O` carry the three moneyline markets alone
- **AND** every match is a row of `X`

#### Scenario: Seasons pricing different markets keep every match

- **GIVEN** one season priced on the moneyline and totals, and one on the moneyline alone
- **WHEN** the user extracts training data of both seasons
- **THEN** `Y` and `O` carry the three moneyline markets alone
- **AND** the matches of both seasons are rows of `X`

### Requirement: Statistic markets are settled
A market on a statistic other than the score SHALL be settled as a market on the score is, on the counts of its
statistic in place of the score: a post-play target on the counts of its period, from the post-play row or from the
in-play row at the period's end, and an in-play target on the running `home_<statistic>` and `away_<statistic>` at the
target moment.

#### Scenario: A corners total settled post play
- **GIVEN** odds pricing `corners_total_over_regulation` with the line 9.5, and statistics with 6 home and 5 away
  corners in regulation
- **WHEN** the user extracts the training data with a post-play target
- **THEN** its `corners_total_over_regulation__postplay__0min` target is 1

#### Scenario: A corners total settled in play
- **GIVEN** odds pricing `corners_total_over_regulation` with the line 4.5, and statistics with 3 home and 1 away
  corners at the 45-minute in-play row
- **WHEN** the user extracts the training data with the target `inplay` at 45 minutes
- **THEN** its `corners_total_over_regulation__inplay__45min` target is 0
