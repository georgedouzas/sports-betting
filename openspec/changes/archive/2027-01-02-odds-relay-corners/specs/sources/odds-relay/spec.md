## ADDED Requirements

### Requirement: Corners total

When `markets` names `corners_over_under`, the source SHALL give the full match total of corners as
`corners_total_over_regulation` and `corners_total_under_regulation`, at the provider's line whose two prices are
closest, in `corners_total_line_regulation`. The lay prices of an exchange SHALL take their own line. A line without
both prices MUST NOT be quoted, and the corners of a half MUST be left out. The default `markets` MUST NOT include the
corners.

#### Scenario: Main line

- **WHEN** `unibet` prices 9.5 corners at 1.7 and 2.1, and 10.5 corners at 2.0 and 1.8
- **THEN** its row has `corners_total_line_regulation` 10.5, `corners_total_over_regulation` 2.0 and
  `corners_total_under_regulation` 1.8

#### Scenario: Default markets

- **WHEN** a caller gets the items of `OddsRelayOddsSource(key_env='ODDSRELAY_KEY')`
- **THEN** no item requests `corners_over_under`
