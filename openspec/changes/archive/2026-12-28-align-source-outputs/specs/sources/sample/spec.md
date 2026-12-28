## MODIFIED Requirements

### Requirement: Sample snapshot types

The sample sources SHALL return `date` as a UTC timestamp and `event_time` as whole minutes, an integer. Given no
items, they MUST return an empty data frame.

#### Scenario: No payloads

- **WHEN** a user calls `SampleSoccerStatsSource().get_data(items=[])`
- **THEN** it returns an empty data frame

#### Scenario: Half-time in minutes

- **WHEN** a user reads the England 2024 statistics with `get_data`
- **THEN** the in-play `event_time` is 45 and the pre-play `event_time` is 0
