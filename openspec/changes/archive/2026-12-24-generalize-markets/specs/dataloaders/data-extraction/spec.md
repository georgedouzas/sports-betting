# Delta for dataloaders/data-extraction

## ADDED Requirements

### Requirement: Known markets are settled
A market of the market model SHALL be settled from the statistics of its match. A post-play target SHALL use the
scores of the market's period. An in-play target SHALL use the running `home_score` and `away_score` at the target
moment, and SHALL be refused with `ValueError` for a market whose period is neither `regulation` nor `game`.

#### Scenario: A quarter market in play is refused
- **WHEN** the user extracts `moneyline_home_1q` with `target_event_status='inplay'`
- **THEN** a `ValueError` is raised whose message names `moneyline_home_1q`

### Requirement: Line markets settle against the selected odds
A line market SHALL settle against the line of the selected `odds_type` at the latest odds moment the features may use.
A match without that line SHALL have a missing target for that market.

#### Scenario: A push is void
- **GIVEN** a match won 2 to 1 whose selected odds quote `total_line_regulation` 3
- **WHEN** the user extracts the training data with those odds
- **THEN** its `total_over_regulation__postplay__0min` target is 0.5

### Requirement: Lines are features
Each line column of the selected `odds_type` SHALL become a feature of `X`, named `{line column}__{event_status}__{n}min`
at each odds moment the input horizon keeps, since the line is known when the bet is placed.

#### Scenario: A totals line is a feature
- **WHEN** the user extracts the England sample with `odds_type='market_average'`
- **THEN** `X` contains `total_line_regulation__preplay__0min`, and its values are 2.5

## MODIFIED Requirements

### Requirement: Target column naming
`Y` SHALL hold one column per market, named `{market}__{target_event_status}__{n}min`. A market of the market model
SHALL take the value it settles to, as "Known markets are settled" says. Any other market SHALL take the value of the
statistics column of the same name at the target moment.

#### Scenario: Default postplay targets
- **WHEN** the user calls `extract_train_data()` on data whose markets are `home_goals` and `away_goals`
- **THEN** the columns of `Y` are `['home_goals__postplay__0min', 'away_goals__postplay__0min']`

#### Scenario: In-play targets
- **WHEN** the user calls `extract_train_data(odds_type='market_average', target_event_status='inplay',
  target_event_time=pd.Timedelta('60min'))`
- **THEN** `Y` contains `moneyline_home_regulation__inplay__60min`

### Requirement: Layout is derived from the data
The dataloader SHALL derive the layout from the snapshots. The odds providers SHALL come from the `provider` column.
The markets SHALL be the odds value columns. The features SHALL be the statistics value columns. A statistics column
whose non-null values are constant within every match SHALL be fixed. Any other statistics column, and every odds
column, SHALL be time varying.

#### Scenario: Providers and markets come from the odds
- **GIVEN** a `BaseDataLoader` subclass whose odds carry one provider `acme` and one value column `moneyline_home_regulation`
- **WHEN** the user calls `get_odds_types()` and then `extract_train_data(odds_type='acme')`
- **THEN** `get_odds_types()` returns `['acme']`
- **AND** `Y` has the single column `moneyline_home_regulation__postplay__0min`
- **AND** `O` has the single column `acme__moneyline_home_regulation__preplay__0min`

### Requirement: A dataloader of your own
`BaseDataLoader(param_grid=None)` SHALL be abstract, and instantiating it SHALL raise `TypeError`. A subclass that
implements `_load_snapshots`, returning the `stats` and `odds` snapshots, SHALL support every extraction method,
`get_odds_types`, `save` and `load_dataloader`. Its `sources_` SHALL be an empty tuple.

#### Scenario: The base cannot be instantiated
- **WHEN** the user calls `BaseDataLoader()`
- **THEN** a `TypeError` is raised whose message contains `abstract`

#### Scenario: A subclass with snapshots in memory
- **GIVEN** a subclass whose `_load_snapshots` returns one pre-match feature, one postplay `moneyline_home_regulation` and odds from
  `acme`
- **WHEN** the user calls `extract_train_data(odds_type='acme')`
- **THEN** `Y` has the column `moneyline_home_regulation__postplay__0min`
