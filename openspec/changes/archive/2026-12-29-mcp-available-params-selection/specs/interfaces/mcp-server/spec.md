## MODIFIED Requirements

### Requirement: available_params
`available_params` SHALL take the data selection arguments and return a list of objects, each one a league, division
and season combination the statistics source publishes. It SHALL return only the combinations whose league, division
and year are among the `leagues`, `divisions` and `years` it is given, and a selection argument left out SHALL allow
every value.

#### Scenario: Parameters are returned
- **WHEN** a client calls `available_params` with `stats='football_data'`, `odds='football_data'` and
  `leagues=['England']`
- **THEN** the result is a non-empty list
- **AND** every object in it has `league` `England`

#### Scenario: No selection lists everything
- **WHEN** a client calls `available_params` with `stats='football_data'` alone
- **THEN** the result equals the statistics source's `get_all_params()`
