## ADDED Requirements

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

## MODIFIED Requirements

### Requirement: Resolved moment attributes
After an extraction, the dataloader SHALL expose the resolved `target_event_status_`, `target_event_time_`,
`input_event_status_` and `input_event_time_`, the odds type `odds_type_`, the sorted providers `odds_types_`, the
odds of every provider `odds_`, the market columns `targets_`, and the column indexes `input_cols_`, `output_cols_`
and `odds_cols_`. `output_cols_` SHALL be `None` after an exploration extraction.

#### Scenario: Defaults are resolved
- **WHEN** the user extracts training data with `odds_type='market_average'` and no moments
- **THEN** `target_event_status_` is `'postplay'` and `target_event_time_` is `pd.Timedelta('0min')`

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

### Requirement: Lines are features
Each line column of every provider SHALL become a feature of `X`, named
`{provider}__{line column}__{event_status}__{n}min` at each odds moment the input horizon keeps, since the line is
known when the bet is placed.

#### Scenario: A totals line is a feature
- **WHEN** the user extracts the England sample with `odds_type='market_average'`
- **THEN** `X` contains `market_average__total_line_regulation__preplay__0min`, and its values are 2.5

### Requirement: Fixtures are future matches without a target snapshot
`extract_fixtures_data` SHALL keep only matches whose `date` is at or after the current UTC time. It SHALL exclude
every match that already has a snapshot at the stored target moment. Its odds SHALL be those of `odds_type_`, and its
features SHALL carry every provider's implied probabilities and lines.

#### Scenario: The upcoming match is returned
- **GIVEN** snapshots with played matches and one upcoming match between Arsenal and Chelsea
- **WHEN** the user extracts training data with `odds_type='market_average'` and then calls `extract_fixtures_data()`
- **THEN** the fixtures `X` has the single row with `home_team` `Arsenal` and `away_team` `Chelsea`
