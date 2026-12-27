# Spec Delta

## ADDED Requirements

### Requirement: Listing the params

`get_all_params()` SHALL return the params a source can list, as a list of dictionaries, each one combination of
values a grid may select. By default it SHALL return the distinct `params` of `get_items()`, in the source's order. A
source MAY override it to list without a request, and MUST then list only keys whose values it knows in full.

#### Scenario: A catalogue listed

- **GIVEN** a source holding England 2024 and Spain 2024
- **WHEN** a caller calls `get_all_params()`
- **THEN** it returns `[{'league': 'England', 'division': 1, 'year': 2024}, {'league': 'Spain', 'division': 1,
  'year': 2024}]`

#### Scenario: Items sharing their params

- **GIVEN** a source holding a results item and a fixtures item of England 2024
- **WHEN** a caller calls `get_all_params()`
- **THEN** England 2024 is listed once

### Requirement: Required params

A source SHALL name in the `ClassVar` `required_params` the keys every dictionary of a grid must name, `[]` by
default. `get_items` MUST raise `ValueError` naming the missing keys when a dictionary of the grid lacks one, or when
there is no grid and `required_params` is not empty, before any request. A key outside `required_params` that a grid
leaves out SHALL allow every value.

#### Scenario: A required key left out

- **GIVEN** a source whose `required_params` is `['date']`
- **WHEN** a caller calls `get_items(param_grid={'league': ['England']})`
- **THEN** Python raises `ValueError` naming `date`

#### Scenario: No grid for a source requiring keys

- **GIVEN** a source whose `required_params` is `['date']`
- **WHEN** a caller calls `get_data()`
- **THEN** Python raises `ValueError` naming `date`, and nothing is requested
