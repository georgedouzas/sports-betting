# Delta for interfaces/mcp-server

## MODIFIED Requirements

### Requirement: extract_exploration_data
`extract_exploration_data` SHALL take the same arguments as `extract_train_data` except `output` and `odds_type`, and
return an object with the records `X` of the features alone, with no targets and no odds.

#### Scenario: The moment arguments are reachable
- **WHEN** a client reads the input schema of `extract_exploration_data`
- **THEN** it has `target_event_status`, `target_event_time`, `input_event_status`, `input_event_time` and
  `drop_na_thres`

#### Scenario: No odds type
- **WHEN** a client reads the input schema of `extract_exploration_data`
- **THEN** it has no `odds_type`
