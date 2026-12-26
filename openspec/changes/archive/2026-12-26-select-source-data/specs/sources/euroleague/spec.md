## MODIFIED Requirements

### Requirement: Empty EuroLeague payloads

`get_data` SHALL return an empty data frame when no item holds a game.

#### Scenario: No payloads

- **WHEN** a caller calls `EuroLeagueStats().get_data(items=[])`
- **THEN** it returns an empty data frame
