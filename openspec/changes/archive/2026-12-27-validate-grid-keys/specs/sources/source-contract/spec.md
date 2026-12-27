# Spec Delta

## MODIFIED Requirements

### Requirement: Item selection by param_grid

`get_items(*, param_grid=None)` SHALL return the items whose `params` match the grid, in the source's order. Without a
grid it SHALL return every item. A grid SHALL be a dictionary of lists, or a list of such dictionaries matched as their
union. An item SHALL match a dictionary when each key its `params` carry holds a listed value, so a key the `params`
lack does not constrain it. A grid of another form MUST raise `TypeError`. A key outside `GRID_KEYS` MUST raise
`ValueError` naming it.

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

#### Scenario: An unknown key

- **WHEN** a caller calls `get_items(param_grid={'leauge': ['England']})`
- **THEN** Python raises `ValueError`
- **AND** the message names `leauge` and the keys of `GRID_KEYS`

## ADDED Requirements

### Requirement: The keys a grid may name

`GRID_KEYS` SHALL name the keys a `param_grid` may name, in this order: `league`, `division`, `year`, `date`,
`event_status` and `event_time`. `check_param_grid(param_grid, keys)` SHALL return the grid as a list of dictionaries,
or `None` without a grid. It MUST raise `TypeError` for a grid of another form, and `ValueError` naming each key
outside `keys` and the keys allowed. Every source and the `DataLoader` SHALL check their grids through it.

#### Scenario: A dictionary becomes a list

- **WHEN** a caller calls `check_param_grid({'league': ['England']}, GRID_KEYS)`
- **THEN** it returns `[{'league': ['England']}]`

#### Scenario: A key outside the keys given

- **WHEN** a caller calls `check_param_grid({'date': [kickoff]}, ['league', 'division', 'year'])`
- **THEN** Python raises `ValueError` naming `date`
