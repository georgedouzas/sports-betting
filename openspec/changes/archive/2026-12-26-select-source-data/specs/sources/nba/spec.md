## MODIFIED Requirements

### Requirement: Empty NBA payloads

`get_data` SHALL return an empty data frame when no item holds a kept game.

#### Scenario: No payloads

- **WHEN** a caller calls `NBAStats().get_data(items=[])`
- **THEN** it returns an empty data frame
