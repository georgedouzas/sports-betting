## MODIFIED Requirements

### Requirement: Snapshot output

`get_data` SHALL return a long data frame with one row per match and moment, carrying `event_status`, `event_time` in
whole minutes as an integer, the kick-off instant `date` as a UTC timestamp, `league`, `division`, `year`,
`home_team` and `away_team`, so that `date + event_time` is the wall-clock instant of a snapshot. An odds source MUST
also carry a `provider` column, one column per market and the lines of "Odds lines".

#### Scenario: Statistics source builds moments

- **GIVEN** the `MyStatsSource` example source of the `BaseStatsSource` documentation and one played match scored 2 to 1
- **WHEN** a caller gets the data of its items
- **THEN** the event statuses are `preplay` and `postplay`, and the post-play `home_score` is 2

#### Scenario: One type for every source

- **WHEN** a caller gets the data of any bundled or network source
- **THEN** `date` has a UTC timestamp dtype and `event_time` an integer dtype

## ADDED Requirements

### Requirement: Snapshot types are validated

`get_data` SHALL validate the snapshots a source returns against a declared schema of the event and identity columns.
A `date` without a time zone, an `event_time` that is not whole minutes, or a missing identity column MUST raise
`pandera.errors.SchemaError`. An empty frame, the data of no items, MUST pass.

#### Scenario: A date without a time zone is refused

- **GIVEN** a source whose `_get_data` returns `date` as a timestamp without a time zone
- **WHEN** a caller gets its data
- **THEN** a `pandera.errors.SchemaError` is raised

#### Scenario: A time delta is refused

- **GIVEN** a source whose `_get_data` returns `event_time` as `pd.Timedelta('0min')`
- **WHEN** a caller gets its data
- **THEN** a `pandera.errors.SchemaError` is raised
