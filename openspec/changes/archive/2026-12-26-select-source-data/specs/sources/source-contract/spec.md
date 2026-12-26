## ADDED Requirements

### Requirement: Item selection by param_grid

`get_items(*, param_grid=None)` SHALL return the items whose `params` match the grid, in the source's order. Without a
grid it SHALL return every item. A grid SHALL be a dictionary of lists, or a list of such dictionaries matched as their
union. An item SHALL match a dictionary when each key its `params` carry holds a listed value, so a key the `params`
lack does not constrain it. A grid of another form MUST raise `TypeError`.

#### Scenario: Selecting a season

- **GIVEN** a source holding England 2024 and Spain 2024
- **WHEN** a caller calls `get_items(param_grid={'league': ['England']})`
- **THEN** only the England 2024 item is returned

#### Scenario: A union of grids

- **WHEN** a caller calls `get_items(param_grid=[{'league': ['England']}, {'league': ['Spain']}])`
- **THEN** both items are returned

#### Scenario: A key the items lack

- **WHEN** a caller calls `get_items(param_grid={'league': ['England'], 'date': [pd.Timestamp('2024-08-16', tz='UTC')]})`
  on a source whose items carry no `date`
- **THEN** the England 2024 item is returned

#### Scenario: A value that is not a list

- **WHEN** a caller calls `get_items(param_grid={'league': 'England'})`
- **THEN** Python raises `TypeError`

### Requirement: Data of every item by default

`get_data(*, items=None)` SHALL return the long snapshots of the items given. Without items it SHALL return the
snapshots of every item `get_items()` returns. Both arguments of `get_items` and `get_data` MUST be keyword-only.

#### Scenario: Every item by default

- **WHEN** a caller calls `SampleSoccerStats().get_data()`
- **THEN** it returns the snapshots of England 2024 and Spain 2024

#### Scenario: Items passed by position

- **WHEN** a caller calls `SampleSoccerStats().get_data([])`
- **THEN** Python raises `TypeError`

## MODIFIED Requirements

### Requirement: Abstract source contract

`BaseSource` SHALL provide the public `get_items` and `get_data`. A source SHALL implement exactly two methods:
`_get_items(param_grid)`, which returns the items the grid may select, and `_get_data(items)`, which returns the long
snapshots of the items. Instantiating a source class that leaves either method unimplemented MUST raise `TypeError`.

#### Scenario: Base class cannot be instantiated

- **WHEN** a user calls `BaseSource()`
- **THEN** Python raises `TypeError` whose message mentions `abstract`

#### Scenario: Items without a way to get their data

- **WHEN** a user instantiates a `BaseStatsSource` subclass that implements `_get_items` only
- **THEN** Python raises `TypeError` whose message mentions `_get_data`

### Requirement: Snapshot output

`get_data` SHALL return a long data frame with one row per match and moment, carrying `event_status`,
`event_time`, the kick-off instant `date` in UTC, `league`, `division`, `year`, `home_team` and `away_team`, so that
`date + event_time` is the wall-clock instant of a snapshot. An odds source MUST also carry a `provider` column, one
column per market and the lines of "Odds lines".

#### Scenario: Statistics source builds moments

- **GIVEN** the `MyStats` example source of the `BaseStatsSource` documentation and one played match scored 2 to 1
- **WHEN** a caller gets the data of its items
- **THEN** the event statuses are `preplay` and `postplay`, and the post-play `home_score` is 2

## REMOVED Requirements

### Requirement: Schedule need

**Reason**: A source that needs kick-off instants now reads them from the grid's `date` values, so no source takes a
schedule and no flag says which one does.

**Migration**: Remove `needs_schedule` from custom odds sources. Read the instants a source needs from the `param_grid`
passed to `_get_items`.
