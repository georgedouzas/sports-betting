# dataloaders/snapshot-schemas Specification

## Purpose

TBD - created by archiving change rationalize-classes. Update Purpose after archive.

## Requirements

### Requirement: Schemas belong to the dataloaders

`BaseStatsSchema`, `BaseOddsSchema`, `required_col` and `optional_col` SHALL be importable from `sportsbet.dataloaders`,
which builds the schemas of every extraction from the data. They MUST NOT be importable from `sportsbet.sources`, since
a source declares no schema.

#### Scenario: Imported from the dataloaders

- **WHEN** a user runs `from sportsbet.dataloaders import BaseOddsSchema, BaseStatsSchema, optional_col, required_col`
- **THEN** the import succeeds

#### Scenario: Not a source export

- **WHEN** a user runs `from sportsbet.sources import BaseStatsSchema`
- **THEN** Python raises `ImportError`

### Requirement: Snapshot column definitions

`required_col(alias=None)` SHALL define a non-nullable column marked as part of the snapshot identity.
`optional_col(include, fixed, alias=None)` SHALL define a nullable column whose metadata records the event statuses
`include` at which it is meaningful and whether it is `fixed` within a match.

#### Scenario: Required column

- **WHEN** a schema declares `home_team: str = required_col()`
- **THEN** the column is not nullable and its metadata has `snapshot` set to `True`

#### Scenario: Optional column metadata

- **WHEN** a schema declares `stadium_capacity: float = optional_col(include=['preplay'], fixed=True)`
- **THEN** the column metadata has `include` equal to `['preplay']` and `fixed` equal to `True`

### Requirement: Schema metadata accessors

A snapshot schema SHALL list its snapshot identity columns through `list_snapshot_cols()` and return the `include`,
`fixed` and `snapshot` metadata of a column through `get_col_metadata(col)`, empty when the column carries none.

#### Scenario: Identity columns listed

- **WHEN** a caller calls `list_snapshot_cols()` on a statistics schema declaring `date`, `league`, `division`,
  `year`, `home_team` and `away_team` with `required_col`
- **THEN** the result holds `event_status`, `event_time` and those six columns

### Requirement: Event status and time validation

`BaseStatsSchema` and `BaseOddsSchema` SHALL require the columns `event_status` and `event_time`. Validation MUST raise
`pandera.errors.SchemaError` when a status is not `preplay`, `inplay` or `postplay`, when a pre-play time is negative,
when an in-play time is not positive, or when a post-play time is not zero.

#### Scenario: Unknown status

- **WHEN** a row of valid snapshots gets the status `halftime` and the schema validates the frame
- **THEN** validation raises `SchemaError`

#### Scenario: In-play at minute zero

- **WHEN** an `inplay` row gets an event time of zero and the schema validates the frame
- **THEN** validation raises `SchemaError`

#### Scenario: Post-play with a minute

- **WHEN** a `postplay` row gets an event time of ten minutes and the schema validates the frame
- **THEN** validation raises `SchemaError`

### Requirement: Snapshot uniqueness

Schema validation SHALL raise `pandera.errors.SchemaError` when two rows share the same values in every snapshot
identity column.

#### Scenario: Duplicated row

- **WHEN** a frame of valid snapshots gets a copy of its first row appended and the schema validates it
- **THEN** validation raises `SchemaError`

### Requirement: Strict columns

Schema validation SHALL be strict. It MUST raise `pandera.errors.SchemaError` or `pandera.errors.SchemaErrors` for a
column the schema does not declare, and `pandera.errors.SchemaError` for a missing required column. A valid frame MUST
be returned unchanged.

#### Scenario: Undeclared column

- **WHEN** a frame of valid snapshots gets a column `unexpected` and the schema validates it
- **THEN** validation raises `SchemaError` or `SchemaErrors`

#### Scenario: Missing required column

- **WHEN** a frame of valid snapshots loses `home_team` and the schema validates it
- **THEN** validation raises `SchemaError`

#### Scenario: Valid frame

- **WHEN** the schema validates a frame of valid statistics snapshots
- **THEN** the returned frame equals the input

### Requirement: Odds schema markets

`BaseOddsSchema.list_odds_cols()` SHALL return every declared column that is neither a snapshot identity column,
`provider`, nor a line column ending in `_line_<period>`. Validation MUST raise `pandera.errors.SchemaError` when a
`postplay` row carries a price in any of these columns, or when a price is not greater than one.

#### Scenario: Price after the match

- **WHEN** a `postplay` row of valid odds snapshots gets the price 1.23 in every market column and the schema
  validates the frame
- **THEN** validation raises `SchemaError`

#### Scenario: A price that is not decimal

- **WHEN** a `preplay` row of valid odds snapshots gets the price 0.8 in a market column and the schema validates the
  frame
- **THEN** validation raises `SchemaError`

#### Scenario: Lines are not prices

- **WHEN** a caller lists the odds columns of a schema declaring `total_over_regulation`, `total_under_regulation` and
  `total_line_regulation`
- **THEN** it returns `['total_over_regulation', 'total_under_regulation']`
