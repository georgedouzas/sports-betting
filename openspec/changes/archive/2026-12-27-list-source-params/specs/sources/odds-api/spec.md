# Spec Delta

## MODIFIED Requirements

### Requirement: Selection required

`required_params` SHALL be `league`, `division`, `year`, `date`, `event_status` and `event_time`, since the vendor
publishes no catalogue of seasons, kick-offs or moments. Without a grid, or with a dictionary missing one of them,
`get_items` and `get_data` MUST raise `ValueError` before any request is made. Its message MUST name the missing keys.

#### Scenario: No grid

- **WHEN** a caller calls `get_items()`
- **THEN** Python raises `ValueError` whose message names `league`, `division`, `year`, `date`, `event_status` and
  `event_time`

#### Scenario: No request without a selection

- **WHEN** a caller calls `get_data()`
- **THEN** Python raises `ValueError` and no URL is requested

#### Scenario: No dates

- **WHEN** the grid names England division 1 year 2025 and the closing moment, and no `date`
- **THEN** Python raises `ValueError` naming `date`

## REMOVED Requirements

### Requirement: Live odds only without dates

**Reason**: `date` is required, so a grid without it raises rather than selecting the live odds alone.

**Migration**: Name the kick-offs to price in `date`. The live item of each season comes with every grid naming it.

### Requirement: Moments selected by the grid

**Reason**: The moments are required, so the closing-price default goes. Replaced by "Moments named by the grid".

**Migration**: Name `event_status: ['preplay'], event_time: [0]` for the closing price.

## ADDED Requirements

### Requirement: Moments named by the grid

The source SHALL price each combination of the `event_status` and `event_time` values of each dictionary of the grid,
`event_time` in minutes. A moment at `postplay`, or at `preplay` with a minute other than 0, MUST raise `ValueError`
naming the moment.

#### Scenario: Moments from the grid

- **WHEN** the grid is `[{..., 'event_status': ['preplay'], 'event_time': [0]}, {..., 'event_status': ['inplay'],
  'event_time': [45]}]`
- **THEN** the source gives historical items for `preplay` at 0 and `inplay` at 45 only

#### Scenario: A moment that cannot be priced

- **WHEN** the grid names `event_status` `['preplay', 'inplay']` and `event_time` `[0, 45]`
- **THEN** Python raises `ValueError` naming `preplay` at 45

### Requirement: Listed seasons

`get_all_params()` SHALL return, without a request, one dictionary per mapped league and division and per `year` from
the year of `HISTORICAL_START` to the year after the current one, each naming `league`, `division` and `year` alone. A
listed season MAY have no odds, since the vendor publishes no list of what it holds.

#### Scenario: Seasons listed without a request

- **WHEN** a caller calls `get_all_params()` in 2026
- **THEN** it includes `{'league': 'England', 'division': 1, 'year': 2021}` and `{'league': 'NBA', 'division': 1,
  'year': 2027}`
- **AND** no URL is requested
