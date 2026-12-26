## MODIFIED Requirements

### Requirement: Sample snapshot types

The sample sources SHALL return `date` as a UTC timestamp and `event_time` as a time delta. Given no items, they MUST
return an empty data frame.

#### Scenario: No payloads

- **WHEN** a user calls `SampleSoccerStats().get_data(items=[])`
- **THEN** it returns an empty data frame
